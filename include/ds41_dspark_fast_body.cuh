#pragma once

// ============================================================================
// include/ds41_dspark_fast_body.cuh — DSpark Drafter Latency Optimization
//   (Blackwell GB10 sm_121a, 100% 0-ULP Bit-Exact, BINV=1, CUDA-Graph Safe)
//
// Three coordinated pillars gated by `DS41_DSPARK_FAST_P17F` (default 1):
//   17F.1 — 6x DSpark Body mHC-Behind-AR + Fused Ring-Wait/Unpack + mHC Epilogue:
//           * Hides all 6 DSpark `launch_dspark_mhc_project_sinkhorn` projections
//             on `s_aux_` behind the 6 body RoCE AllReduces (zero DRAM contention
//             with Attention/MoE GEMMs, 100% hidden behind RoCE wire latency!).
//           * Fuses `Ring Reduce4 (1-hop FP32)` / `Ring Unpack (2-round BF16-AG)`
//             directly with `dspark_mhc_post_update_norm_quant_256t` across ALL
//             `M_d = 1..128`, preserving Layer-0 `DEDUP_IN` (`B+1 -> B*blk`) and
//             Layer-2 `WRITE_X_PRE` (`d_o_local_` confidence tap) with 0 ULP diffs!
//   17F.2 — Prologue `commit_dspark_window_from_batch` + Coalesced Metadata H2D:
//           * Defers step-t `commit_dspark_window_from_batch` into a bucketed
//             (`C_pad in {8, 16, 32, 64, 96, 128}`) prologue captured INSIDE the
//             single DSpark full CUDA Graph (with automatic safety flush before
//             any intervening `forward_tokens` / checkpoint / reset / truncate!).
//           * Fuses `main_norm + act_quant_mxfp8` (0-ULP exact `double` RMSNorm)
//             and predicates `kv_norm_rope_qdq_scatter` on `slot >= 0`.
//           * Coalesces 11-14 tiny H2D `cudaMemcpyAsync` calls into ONE single
//             pinned `DsparkCoalescedMetaSlab` transfer + 1-CTA in-graph unpack!
//   17F.3 — Forensic Fix `draft = 3.8 ms (C1) / 9.5 ms (C16)` Regression:
//           * Wave-Parallel `dspark_markov_asym_p17f_part_kernel`: eliminates
//             `sm_v[N_WARPS][BC_TILE][12]` SMEM explosion (frees 35+ KB -> `N_WARPS=16`
//             at B=16!) and eliminates ALL serial Lane-0 `topk_lse_push_unique<12>`
//             & 5-stage `topk_lse_merge<12>` calls!
//           * 256-thread Parallel `dspark_asym_lse_final_pack_p17f_kernel`: cuts
//             `R0_Final12` from ~28 us -> ~3-4 us (7x-9x faster, 0-ULP Top-12!).
//           * 0-Stack-Frame Parallel `dspark_reduce_asym_top16_lse_pack_p17f_kernel`:
//             eliminates 1056 B local stack frame, parallelizes 16-lane bitonic
//             Asym 12+2+1+1 merge, 17-lane FP64 `bv_exp`, 16-lane `expf`, 6-lane
//             pool, and unrolls FC1/FC2/OTH -> cuts Bayes-16 from ~92 us -> ~12 us
//             with 0-ULP bit-exact parity!
// ============================================================================

#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"
#include "ds41_dspark_b2_adapter.hpp"
#include "ds41_dspark_packed_head.hpp"
#include "ds41_pack.h"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_tp_policy.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include "ds41_pdl_fused_epilogue.cuh"
#ifndef DS41_DSPARK_P17F_ENGINE_ONLY
#include "ds41_dspark_int8_head.cuh"
#endif
#endif

namespace ds41::dspark_p17f {

// ============================================================================
// 1. Host + Device Configuration, Bucket Policy, & Coalesced Metadata Slab
// ============================================================================

inline constexpr int kMaxMetaBatch   = ds41::kMaxActiveRequests;
inline constexpr int kMaxMetaDraftM  = ds41::kDsparkRouterRows;
inline constexpr int kMaxMhcRingRows = 128;
static_assert(kMaxMetaDraftM == 256 && kMaxMetaBatch + 1 <= 256);
inline constexpr int kMaxMetaCommit  = 128;             // kSwaWindow = 128

// The rollout reads the whole Markov table once per draft token. With one node the INT8 table has 33 MB, more than the
// 24 MiB L2, so a plain scan finds nothing of the previous one. DS41_DSPARK_MK_L2_KEEP_MIB asks L2 to keep that much of
// the INT8 table (evict_last) and streams the rest (evict_first). Cache hints only: order, sums and bits do not change.
inline constexpr int kMkKeepAll = 0x7FFFFFFF;
inline constexpr int kMkL2FitMib = 22; // a table up to this size (two to four nodes) keeps its old hints
inline constexpr int kDefaultMkL2KeepMib = 20; // the fastest on one GB10; 0 = the hints of before
inline int env_mk_l2_keep_mib() noexcept {
    const char* v = std::getenv("DS41_DSPARK_MK_L2_KEEP_MIB");
    return v && v[0] ? std::max(0, std::min(1024, std::atoi(v))) : kDefaultMkL2KeepMib;
}
inline constexpr int mk_keep_rows(int vocab_local, int row_bytes, int n_ctas, int keep_mib) noexcept {
    return keep_mib <= 0 || row_bytes <= 0 || n_ctas <= 0 ||
           static_cast<long long>(vocab_local) * row_bytes <= (static_cast<long long>(kMkL2FitMib) << 20)
        ? kMkKeepAll
        : static_cast<int>((static_cast<long long>(keep_mib) << 20) / row_bytes / n_ctas);
}

inline bool env_dspark_fast_p17f() noexcept {
    const char* v = std::getenv("DS41_DSPARK_FAST_P17F");
    if (!v || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

// Fixed power-aligned commit prologue buckets (`0` => no prologue commit).
// Aligned with `launch_linear_fp8_prequant` tile boundaries (`M <= 8, 16, 32, 64, 96, 128`)
// so padded rows (`slot < 0`) preserve 0-ULP `BINV=1` parity on all real rows!
inline constexpr int kCommitBuckets[6] = {8, 16, 32, 64, 96, 128};

inline int select_commit_bucket(int count) noexcept {
    if (count <= 0) return 0;
    for (int i = 0; i < 6; ++i) {
        if (count <= kCommitBuckets[i]) return kCommitBuckets[i];
    }
    return 0; // > 128 => flush eagerly outside prologue
}

inline uint8_t commit_bucket_id(int count) noexcept {
    if (count <= 0) return 0u;
    for (int i = 0; i < 6; ++i) {
        if (count <= kCommitBuckets[i]) return static_cast<uint8_t>(i + 1);
    }
    return 0u;
}

inline int bucket_size_from_id(uint8_t id) noexcept {
    if (id == 0u || id > 6u) return 0;
    return kCommitBuckets[id - 1u];
}

inline bool can_use_p17f_mhc_behind_ar(
    bool p17f_on,
    int world_size,
    bool has_aux_stream,
    bool has_mhc_events,
    bool has_fused_ring_hook,
    int M_d,
    int H
) noexcept {
    return p17f_on &&
           ds41::tp::tp_feature_policy(world_size).mhc_behind_ar &&
           has_aux_stream &&
           has_mhc_events &&
           has_fused_ring_hook &&
           (M_d >= 1 && M_d <= kMaxMhcRingRows) &&
           (H == ds41::kHiddenSize);
}

inline bool can_use_p17f_prologue_commit(
    bool p17f_on,
    int pending_count,
    bool full_single_graph_path,
    bool graph_allowed,
    bool has_meta_slab
) noexcept {
    return p17f_on &&
           (pending_count > 0 && pending_count <= kMaxMetaCommit) &&
           (select_commit_bucket(pending_count) > 0) &&
           full_single_graph_path &&
           graph_allowed &&
           has_meta_slab;
}

// Single contiguous pinned POD slab packing ALL per-draft + prologue commit metadata.
// Replaces up to 14 separate tiny `cudaMemcpyAsync` H2D calls with ONE transfer (~4.5 KB max)!
struct alignas(64) DsparkCoalescedMetaSlab {
    // Draft batch metadata (B <= 64, M_d <= 256, M_ded = B + 1)
    int32_t  slot_ids[kMaxMetaBatch];
    int32_t  win_start[kMaxMetaBatch];
    int32_t  win_count[kMaxMetaBatch];
    int32_t  draft_ids[kMaxMetaDraftM];
    int32_t  draft_pos[kMaxMetaDraftM];
    int32_t  dedup_ids[kMaxMetaBatch + 1];
    int32_t  prev_toks[kMaxMetaBatch];
    float    temps[kMaxMetaBatch];
    float    top_ps[kMaxMetaBatch];
    uint64_t seeds[kMaxMetaBatch];
    uint64_t spos[kMaxMetaBatch];
    // Optional prologue window commit metadata (C_pad <= 128)
    int32_t  commit_rows[kMaxMetaCommit];
    int32_t  commit_slots[kMaxMetaCommit];
    int32_t  commit_pos[kMaxMetaCommit];
};

static_assert(std::is_trivially_copyable<DsparkCoalescedMetaSlab>::value,
              "DsparkCoalescedMetaSlab must be trivially copyable for pinned H2D memcpy");

// Match the interleaved BF16 pairs used by the eager DSpark seed and queries.
template<class T>
#ifdef __CUDACC__
__host__ __device__
#endif
inline void rotate_kv_pair(T* row, int lane, float s, float c) {
    const int p0 = kHeadDim - kQkRopeHeadDim + 2 * lane;
    const int p1 = p0 + 1;
    const float x0 = static_cast<float>(row[p0]);
    const float x1 = static_cast<float>(row[p1]);
    row[p0] = T(x0 * c - x1 * s);
    row[p1] = T(x0 * s + x1 * c);
}

// A captured rollout keeps only the address of this device descriptor.
// The uncaptured verification publisher selects a fresh mapped slot on every replay.
struct DraftPublication {
    gumbel_top8::DsparkTop8Out* proposals;
    uint64_t* drafted_steps;
    uint64_t sequence;

#ifdef __CUDACC__
    __device__ __forceinline__ void publish(int j, const gumbel_top8::DsparkTop8Out& o) const {
        proposals[j] = o;
        const uint64_t word = (sequence << 4) | uint64_t(j + 1);
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(drafted_steps), "l"(word) : "memory");
    }
#endif
};

#ifdef __CUDACC__

namespace detail_p17f_num {

__device__ __forceinline__ float load_dense_elem(const void* data, uint32_t dtype, size_t idx) {
    if (dtype == ds41::pack::DTYPE_F32) {
        return __ldg(static_cast<const float*>(data) + idx);
    }
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(data) + idx));
}

using ds41::prim::ue8m0_to_float;
using ds41::prim::ue8m0_to_inv_float;
using ds41::prim::ue8m0_from_amax_fp8;
using ds41::prim::float_to_fp8_e4m3;
using ds41::prim::fp8_e4m3_to_float;

__device__ __forceinline__ int dedup_src_row(int m, int B, int blk) {
    const int b = m / blk;
    const int j = m - b * blk;
    return (j == 0) ? b : B;
}

__device__ __forceinline__ void twosum_f32(float& hi, float& lo, float x) {
    const float s = __fadd_rn(hi, x);
    const float v = __fsub_rn(s, hi);
    const float e = __fadd_rn(__fsub_rn(hi, __fsub_rn(s, v)), __fsub_rn(x, v));
    hi = s;
    lo = __fadd_rn(lo, e);
}

__device__ __forceinline__ uint32_t bf16_pair_sq_unsafe(uint32_t w) {
    const uint32_t a0 = w & 0x7FFFu;
    const uint32_t a1 = (w >> 16) & 0x7FFFu;
    const uint32_t b0 = (a0 != 0u) & ((a0 - 0x2080u) >= 0x3F00u);
    const uint32_t b1 = (a1 != 0u) & ((a1 - 0x2080u) >= 0x3F00u);
    return b0 | b1;
}

} // namespace detail_p17f_num

// ============================================================================
// 2. Coalesced Meta Unpack + Predicated Prologue Window Commit
// ============================================================================

template <int = 0>
__global__ void dspark_unpack_meta_slab_kernel(
    const DsparkCoalescedMetaSlab* __restrict__ slab,
    int32_t* __restrict__ out_slot_ids,
    int32_t* __restrict__ out_win_start,
    int32_t* __restrict__ out_win_count,
    int32_t* __restrict__ out_token_ids,
    int32_t* __restrict__ out_positions,
    int32_t* __restrict__ out_dedup_ids,
    uint64_t* __restrict__ out_seeds,
    float* __restrict__ out_temps,
    uint64_t* __restrict__ out_spos,
    float* __restrict__ out_top_ps,
    int32_t* __restrict__ out_prev_toks,
    int32_t* __restrict__ out_commit_rows,
    int32_t* __restrict__ out_commit_slots,
    int32_t* __restrict__ out_commit_pos,
    int B,
    int M_d,
    int C_pad
) {
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    if (tid < B) {
        if (out_slot_ids)  out_slot_ids[tid]  = slab->slot_ids[tid];
        if (out_win_start) out_win_start[tid] = slab->win_start[tid];
        if (out_win_count) out_win_count[tid] = slab->win_count[tid];
        if (out_seeds)     out_seeds[tid]     = slab->seeds[tid];
        if (out_temps)     out_temps[tid]     = slab->temps[tid];
        if (out_spos)      out_spos[tid]      = slab->spos[tid];
        if (out_top_ps)    out_top_ps[tid]    = slab->top_ps[tid];
        if (out_prev_toks) out_prev_toks[tid] = slab->prev_toks[tid];
    }
    for (int row = tid; row < M_d; row += blockDim.x) {
        if (out_token_ids) out_token_ids[row] = slab->draft_ids[row];
        if (out_positions) out_positions[row] = slab->draft_pos[row];
    }
    if (tid <= B && out_dedup_ids) {
        out_dedup_ids[tid] = slab->dedup_ids[tid];
    }
    if (tid < C_pad) {
        if (out_commit_rows)  out_commit_rows[tid]  = slab->commit_rows[tid];
        if (out_commit_slots) out_commit_slots[tid] = slab->commit_slots[tid];
        if (out_commit_pos)   out_commit_pos[tid]   = slab->commit_pos[tid];
    }
}

// 100% 0-ULP bit-exact fused `rt_rmsnorm_bf16_inplace_kernel` + `launch_act_quant_mxfp8`
// specialized for `main_norm` (`D = 5120`). Eliminates 1 launch + 1 `[C_pad, 5120]` DRAM round-trip!
template <int = 0>
__global__ __launch_bounds__(256, 2) void dspark_main_norm_quant_5120_kernel(
    const __nv_bfloat16* __restrict__ x_in, // [M, 5120]
    const void* __restrict__ w,             // [5120]
    uint32_t w_dtype,
    uint8_t* __restrict__ x_fp8,            // [M, 5120]
    uint8_t* __restrict__ x_scale,          // [M, 160]
    int M,
    float eps
) {
    constexpr int D = ds41::kHiddenSize; // 5120
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const __nv_bfloat16* xm = x_in + static_cast<size_t>(m) * D;

    __shared__ __align__(16) __nv_bfloat16 sm_x[D]; // 10 KiB
    __shared__ double sm_sq[256];

    // Exact same thread-strided `d = tid; d < D; d += 256` FP64 accumulation + 128..1 tree
    // as `rt_rmsnorm_bf16_inplace_kernel` -> guaranteed 0-ULP identical `inv_rms`!
    double sum_sq = 0.0;
    for (int d = tid; d < D; d += 256) {
        const __nv_bfloat16 xv = xm[d];
        sm_x[d] = xv;
        const double v = static_cast<double>(__bfloat162float(xv));
        sum_sq += v * v;
    }
    sm_sq[tid] = sum_sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_sq[tid] += sm_sq[tid + s];
        __syncthreads();
    }
    const float inv_rms = static_cast<float>(
        1.0 / sqrt(sm_sq[0] / static_cast<double>(D) + static_cast<double>(eps)));

    for (int d = tid; d < D; d += 256) {
        const float nw = detail_p17f_num::load_dense_elem(w, w_dtype, d);
        sm_x[d] = __float2bfloat16(nw * (__bfloat162float(sm_x[d]) * inv_rms));
    }
    __syncthreads();

    // Exact Block-32 MXFP8 quantization directly from SMEM (8 threads/block-32, 32 blocks/iter, 5 iters)
    constexpr int n_blks = D >> 5; // 160
    uint8_t* fp8_row = x_fp8 + static_cast<size_t>(m) * D;
    uint8_t* sc_row  = x_scale + static_cast<size_t>(m) * n_blks;
    const int grp_id = tid >> 3;
    const int grp_ln = tid & 7;
    const unsigned qmask = 0xFFu << (tid & 24);
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int b = grp_id + it * 32;
        const int d4 = b * 32 + grp_ln * 4;
        const uint2 xv = *reinterpret_cast<const uint2*>(sm_x + d4);
        const float2 fv0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 fv1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv1.x), fabsf(fv1.y)));
        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
        const uint8_t s = detail_p17f_num::ue8m0_from_amax_fp8(amax);
        const float inv_s = detail_p17f_num::ue8m0_to_inv_float(s);
        const uint32_t q0 = detail_p17f_num::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.x * inv_s)));
        const uint32_t q1 = detail_p17f_num::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.y * inv_s)));
        const uint32_t q2 = detail_p17f_num::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.x * inv_s)));
        const uint32_t q3 = detail_p17f_num::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.y * inv_s)));
        *reinterpret_cast<uint32_t*>(fp8_row + d4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (grp_ln == 0) sc_row[b] = s;
    }
}

// Predicated 0-ULP exact DSpark KV norm + RoPE + FP8 QDQ + scatter into `win_kv_pool`.
// Identical arithmetic to `rt_dspark_kv_norm_rope_qdq_scatter_kernel`, skipping rows where `slot_ids[row] < 0`!
template <int = 0>
__global__ void dspark_kv_norm_rope_qdq_scatter_pred_kernel(
    __nv_bfloat16* __restrict__ kv_buf,      // [N, 512]
    const void* __restrict__ kv_norm_w,      // [512]
    uint32_t kv_norm_dtype,
    const int32_t* __restrict__ positions,   // [N]
    const float* __restrict__ freqs32,       // [32]
    const int32_t* __restrict__ slot_ids,    // [N] (< 0 => padded dummy row, skip!)
    __nv_bfloat16* __restrict__ win_kv_pool, // [max_slots, 128, 512]
    int N,
    float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int slot = __ldg(slot_ids + row);
    if (slot < 0) return;

    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    __nv_bfloat16* xm = kv_buf + static_cast<size_t>(row) * ds41::kHeadDim;
    __shared__ __align__(16) __nv_bfloat16 sm_x[ds41::kHeadDim];
    __shared__ double sm_sq[256];

    const __nv_bfloat16 b0 = xm[tid];
    const __nv_bfloat16 b1 = xm[tid + 256];
    sm_x[tid] = b0;
    sm_x[tid + 256] = b1;
    const double v0 = static_cast<double>(__bfloat162float(b0));
    const double v1 = static_cast<double>(__bfloat162float(b1));
    sm_sq[tid] = v0 * v0 + v1 * v1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_sq[tid] += sm_sq[tid + s];
        __syncthreads();
    }
    const float inv_rms = static_cast<float>(
        1.0 / sqrt(sm_sq[0] / static_cast<double>(ds41::kHeadDim) + static_cast<double>(eps)));

    {
        const float w0 = detail_p17f_num::load_dense_elem(kv_norm_w, kv_norm_dtype, tid);
        const float w1 = detail_p17f_num::load_dense_elem(kv_norm_w, kv_norm_dtype, tid + 256);
        sm_x[tid]       = __float2bfloat16(w0 * (__bfloat162float(b0) * inv_rms));
        sm_x[tid + 256] = __float2bfloat16(w1 * (__bfloat162float(b1) * inv_rms));
    }
    __syncthreads();

    const int pos = __ldg(positions + row);
    if (tid < 32) {
        const float ang = static_cast<float>(pos) * __ldg(freqs32 + tid);
        float s, c;
        sincosf(ang, &s, &c);
        rotate_kv_pair(sm_x, tid, s, c);
    }
    __syncthreads();

    // Block-32 FP8 QDQ + scatter into `win_kv_pool[slot, pos & 127, 0..511]`
    const int grp = tid >> 4;   // 0..15 (16 blocks of 32)
    const int gln = tid & 15;   // 0..15 (2 elems/thread)
    const unsigned qmask = (gln < 16) ? (0xFFFFu << (tid & 16)) : 0xFFFFFFFFu;
    const int d0 = grp * 32 + gln;
    const int d1 = d0 + 16;
    const float f0 = __bfloat162float(sm_x[d0]);
    const float f1 = __bfloat162float(sm_x[d1]);
    float amax = fmaxf(fabsf(f0), fabsf(f1));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
    const uint8_t sc_u8 = detail_p17f_num::ue8m0_from_amax_fp8(amax);
    const float inv_s = detail_p17f_num::ue8m0_to_inv_float(sc_u8);
    const float sc_f  = detail_p17f_num::ue8m0_to_float(sc_u8);
    const uint8_t q0 = detail_p17f_num::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0 * inv_s)));
    const uint8_t q1 = detail_p17f_num::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1 * inv_s)));
    const float dq0 = detail_p17f_num::fp8_e4m3_to_float(q0) * sc_f;
    const float dq1 = detail_p17f_num::fp8_e4m3_to_float(q1) * sc_f;

    __nv_bfloat16* dst = win_kv_pool +
        (static_cast<size_t>(slot) * ds41::kSwaWindow + static_cast<size_t>(pos & (ds41::kSwaWindow - 1))) *
        ds41::kHeadDim;
    dst[d0] = __float2bfloat16(dq0);
    dst[d1] = __float2bfloat16(dq1);
}

// ============================================================================
// 3. Fused Ring-Reduce4 / Ring-Unpack-BF16AG + DSpark mHC Epilogue
//    Supports ALL M = 1..128, Layer-0 DEDUP_IN, WRITE_FP8, and WRITE_X_PRE!
//    100% 0-ULP bit-exact with `ring_allreduce_f32 + dspark_mhc_post_update_norm_quant_256t`!
// ============================================================================

template <bool IS_BF16_AG, bool DEDUP_IN, bool WRITE_FP8, bool WRITE_X_PRE, int W = 4>
__global__ __launch_bounds__(256, 2) void dspark_ring_fused_mhc_epilogue_256t_kernel(
    const ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag,
    const float* __restrict__ self_f32,
    const __nv_bfloat16* __restrict__ h4_in,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    const float* __restrict__ next_pre_mix,
    const void* __restrict__ next_norm_w,
    uint32_t next_norm_dtype,
    __nv_bfloat16* __restrict__ h4_out,
    float* __restrict__ out_rsqrt,
    __nv_bfloat16* __restrict__ x_out,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    __nv_bfloat16* __restrict__ x_pre_out,
    int M, int B, int blk, int H, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const float* r0 = nullptr; const float* r1 = nullptr;
    const float* r2 = nullptr; const float* r3 = nullptr;
    const uint16_t* q0 = nullptr; const uint16_t* q1 = nullptr;
    const uint16_t* q2 = nullptr; const uint16_t* q3 = nullptr;
    size_t q_off1 = 0u, q_off2 = 0u, q_off3 = 0u;
    if constexpr (IS_BF16_AG) {
        if (!ds41::pdl_epilogue::detail::resolve_ring_bf16ag_ptrs<W>(ctrl, ds, seq_lag, q0, q1, q2, q3)) return;
        const size_t q_base = ds41::pdl_epilogue::detail::bf16ag_part_elems<W>(M, H);
        q_off1 = q_base;
        q_off2 = 2u * q_base;
        q_off3 = 3u * q_base;
    } else {
        if (!ds41::pdl_epilogue::detail::resolve_ring_f32_ptrs<W>(ctrl, ds, seq_lag, self_f32, r0, r1, r2, r3)) return;
    }

    const int src_m = DEDUP_IN ? detail_p17f_num::dedup_src_row(m, B, blk) : m;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const size_t in_base  = static_cast<size_t>(src_m) * 4u * static_cast<size_t>(H);
    const size_t out_base = static_cast<size_t>(m) * 4u * static_cast<size_t>(H);
    const size_t row_off  = static_cast<size_t>(m) * static_cast<size_t>(H);
    const int n8 = H >> 3;

    __shared__ __align__(16) __nv_bfloat16 sm_x[ds41::kHiddenSize];
    __shared__ float  sm_hc[24];
    __shared__ double sm_w_h4[8];
    __shared__ double sm_w_x[8];
    __shared__ float  sm_inv_rms;

    if (tid < 16)      sm_hc[tid] = __ldg(hc_comb + static_cast<size_t>(src_m) * 16u + tid);
    else if (tid < 20) sm_hc[tid] = __ldg(hc_post + static_cast<size_t>(src_m) * 4u + (tid - 16));
    else if (tid < 24) sm_hc[tid] = __ldg(next_pre_mix + static_cast<size_t>(src_m) * 4u + (tid - 20));
    __syncthreads();

    const float c00 = sm_hc[0],  c01 = sm_hc[1],  c02 = sm_hc[2],  c03 = sm_hc[3];
    const float c10 = sm_hc[4],  c11 = sm_hc[5],  c12 = sm_hc[6],  c13 = sm_hc[7];
    const float c20 = sm_hc[8],  c21 = sm_hc[9],  c22 = sm_hc[10], c23 = sm_hc[11];
    const float c30 = sm_hc[12], c31 = sm_hc[13], c32 = sm_hc[14], c33 = sm_hc[15];
    const float p0  = sm_hc[16], p1  = sm_hc[17], p2  = sm_hc[18], p3  = sm_hc[19];
    const float pm0 = sm_hc[20], pm1 = sm_hc[21], pm2 = sm_hc[22], pm3 = sm_hc[23];

    const uint4* in0 = reinterpret_cast<const uint4*>(h4_in + in_base + 0 * H);
    const uint4* in1 = reinterpret_cast<const uint4*>(h4_in + in_base + 1 * H);
    const uint4* in2 = reinterpret_cast<const uint4*>(h4_in + in_base + 2 * H);
    const uint4* in3 = reinterpret_cast<const uint4*>(h4_in + in_base + 3 * H);
    uint4* out0 = h4_out ? reinterpret_cast<uint4*>(h4_out + out_base + 0 * H) : nullptr;
    uint4* out1 = h4_out ? reinterpret_cast<uint4*>(h4_out + out_base + 1 * H) : nullptr;
    uint4* out2 = h4_out ? reinterpret_cast<uint4*>(h4_out + out_base + 2 * H) : nullptr;
    uint4* out3 = h4_out ? reinterpret_cast<uint4*>(h4_out + out_base + 3 * H) : nullptr;
    uint4* sm4  = reinterpret_cast<uint4*>(sm_x);
    uint4* pre4 = (WRITE_X_PRE && x_pre_out != nullptr)
        ? reinterpret_cast<uint4*>(x_pre_out + static_cast<size_t>(m) * H)
        : nullptr;

    double d_sq_h4 = 0.0;
    double d_sq_x  = 0.0;
    float h4_hi = 0.0f, h4_lo = 0.0f;
    float x_hi  = 0.0f, x_lo  = 0.0f;

    auto process_pair = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, float2 sub_p,
                            uint32_t& o0_r, uint32_t& o1_r, uint32_t& o2_r, uint32_t& o3_r, uint32_t& rx_out) {
        const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
        const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
        const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
        const float2 s3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(
            c00*s0.x + c10*s1.x + c20*s2.x + c30*s3.x + p0*sub_p.x,
            c00*s0.y + c10*s1.y + c20*s2.y + c30*s3.y + p0*sub_p.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(
            c01*s0.x + c11*s1.x + c21*s2.x + c31*s3.x + p1*sub_p.x,
            c01*s0.y + c11*s1.y + c21*s2.y + c31*s3.y + p1*sub_p.y);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(
            c02*s0.x + c12*s1.x + c22*s2.x + c32*s3.x + p2*sub_p.x,
            c02*s0.y + c12*s1.y + c22*s2.y + c32*s3.y + p2*sub_p.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(
            c03*s0.x + c13*s1.x + c23*s2.x + c33*s3.x + p3*sub_p.x,
            c03*s0.y + c13*s1.y + c23*s2.y + c33*s3.y + p3*sub_p.y);
        o0_r = *reinterpret_cast<const uint32_t*>(&b0); o1_r = *reinterpret_cast<const uint32_t*>(&b1);
        o2_r = *reinterpret_cast<const uint32_t*>(&b2); o3_r = *reinterpret_cast<const uint32_t*>(&b3);
        const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1),
                     f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
        if (out_rsqrt != nullptr) {
            const uint32_t bad = detail_p17f_num::bf16_pair_sq_unsafe(o0_r) |
                                 detail_p17f_num::bf16_pair_sq_unsafe(o1_r) |
                                 detail_p17f_num::bf16_pair_sq_unsafe(o2_r) |
                                 detail_p17f_num::bf16_pair_sq_unsafe(o3_r);
            if (__builtin_expect(bad == 0u, 1)) {
                detail_p17f_num::twosum_f32(h4_hi, h4_lo, f0.x * f0.x);
                detail_p17f_num::twosum_f32(h4_hi, h4_lo, f0.y * f0.y);
                detail_p17f_num::twosum_f32(h4_hi, h4_lo, f1.x * f1.x);
                detail_p17f_num::twosum_f32(h4_hi, h4_lo, f1.y * f1.y);
                detail_p17f_num::twosum_f32(h4_hi, h4_lo, f2.x * f2.x);
                detail_p17f_num::twosum_f32(h4_hi, h4_lo, f2.y * f2.y);
                detail_p17f_num::twosum_f32(h4_hi, h4_lo, f3.x * f3.x);
                detail_p17f_num::twosum_f32(h4_hi, h4_lo, f3.y * f3.y);
            } else {
                d_sq_h4 += static_cast<double>(f0.x) * static_cast<double>(f0.x) + static_cast<double>(f0.y) * static_cast<double>(f0.y);
                d_sq_h4 += static_cast<double>(f1.x) * static_cast<double>(f1.x) + static_cast<double>(f1.y) * static_cast<double>(f1.y);
                d_sq_h4 += static_cast<double>(f2.x) * static_cast<double>(f2.x) + static_cast<double>(f2.y) * static_cast<double>(f2.y);
                d_sq_h4 += static_cast<double>(f3.x) * static_cast<double>(f3.x) + static_cast<double>(f3.y) * static_cast<double>(f3.y);
            }
        }
        const __nv_bfloat162 bx = __floats2bfloat162_rn(
            pm0*f0.x + pm1*f1.x + pm2*f2.x + pm3*f3.x,
            pm0*f0.y + pm1*f1.y + pm2*f2.y + pm3*f3.y);
        rx_out = *reinterpret_cast<const uint32_t*>(&bx);
        const float2 bxf = __bfloat1622float2(bx);
        if (__builtin_expect(detail_p17f_num::bf16_pair_sq_unsafe(rx_out) == 0u, 1)) {
            detail_p17f_num::twosum_f32(x_hi, x_lo, bxf.x * bxf.x);
            detail_p17f_num::twosum_f32(x_hi, x_lo, bxf.y * bxf.y);
        } else {
            d_sq_x += static_cast<double>(bxf.x) * static_cast<double>(bxf.x) + static_cast<double>(bxf.y) * static_cast<double>(bxf.y);
        }
    };

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int i = tid + it * 256;
        if (i < n8) {
            const uint4 v0 = __ldg(in0 + i), v1 = __ldg(in1 + i), v2 = __ldg(in2 + i), v3 = __ldg(in3 + i);
            float2 sub0, sub1, sub2, sub3;
            const size_t elem_off = row_off + static_cast<size_t>(i) * 8u;
            if constexpr (IS_BF16_AG) {
                ds41::pdl_epilogue::detail::load_bf16ag_quarter_pairs<W>(
                    q0, q1, q2, q3, q_off1, q_off2, q_off3, elem_off, sub0, sub1, sub2, sub3);
            } else {
                ds41::pdl_epilogue::detail::load_reduce4_f32_as_bf16_pairs<W>(
                    r0, r1, r2, r3, elem_off, sub0, sub1, sub2, sub3);
            }
            uint4 o0, o1, o2, o3, ox;
            process_pair(v0.x, v1.x, v2.x, v3.x, sub0, o0.x, o1.x, o2.x, o3.x, ox.x);
            process_pair(v0.y, v1.y, v2.y, v3.y, sub1, o0.y, o1.y, o2.y, o3.y, ox.y);
            process_pair(v0.z, v1.z, v2.z, v3.z, sub2, o0.z, o1.z, o2.z, o3.z, ox.z);
            process_pair(v0.w, v1.w, v2.w, v3.w, sub3, o0.w, o1.w, o2.w, o3.w, ox.w);
            if (out0 != nullptr) { out0[i] = o0; out1[i] = o1; out2[i] = o2; out3[i] = o3; }
            sm4[i] = ox;
            if (pre4 != nullptr) pre4[i] = ox;
        }
    }

    d_sq_h4 += static_cast<double>(h4_hi) + static_cast<double>(h4_lo);
    d_sq_x  += static_cast<double>(x_hi)  + static_cast<double>(x_lo);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, d_sq_h4, off);
        d_sq_x  += __shfl_down_sync(0xFFFFFFFFu, d_sq_x, off);
    }
    if (lane == 0) { sm_w_h4[wid] = d_sq_h4; sm_w_x[wid] = d_sq_x; }
    __syncthreads();

    if (tid == 0 && out_rsqrt != nullptr) {
        const double tot_h4 = sm_w_h4[0]+sm_w_h4[1]+sm_w_h4[2]+sm_w_h4[3]+sm_w_h4[4]+sm_w_h4[5]+sm_w_h4[6]+sm_w_h4[7];
        out_rsqrt[m] = static_cast<float>(1.0 / sqrt(tot_h4 / static_cast<double>(4 * H) + static_cast<double>(eps)));
    } else if (tid == 32) {
        const double tot_x = sm_w_x[0]+sm_w_x[1]+sm_w_x[2]+sm_w_x[3]+sm_w_x[4]+sm_w_x[5]+sm_w_x[6]+sm_w_x[7];
        sm_inv_rms = static_cast<float>(1.0 / sqrt(tot_x / static_cast<double>(H) + static_cast<double>(eps)));
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    __nv_bfloat16* dst = x_out + static_cast<size_t>(m) * H;
    const int n_blks = H >> 5;
    if constexpr (WRITE_FP8) {
        uint8_t* fp8_row = act_fp8_out + static_cast<size_t>(m) * H;
        uint8_t* sc_row  = act_sc_out  + static_cast<size_t>(m) * n_blks;
        const int grp_id = tid >> 3, grp_ln = tid & 7;
        const unsigned qmask = 0xFFu << (tid & 24);
        #pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int b = grp_id + it * 32;
            if (b < n_blks) {
                const int d4 = b * 32 + grp_ln * 4;
                const uint2 xv = *reinterpret_cast<const uint2*>(sm_x + d4);
                const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 fw0, fw1;
                if (next_norm_dtype == ds41::pack::DTYPE_BF16) {
                    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(next_norm_w) + d4));
                    fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                    fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                } else {
                    const float* nw = static_cast<const float*>(next_norm_w) + d4;
                    fw0 = make_float2(__ldg(nw + 0), __ldg(nw + 1));
                    fw1 = make_float2(__ldg(nw + 2), __ldg(nw + 3));
                }
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(fw0.x * (fx0.x * inv_rms), fw0.y * (fx0.y * inv_rms));
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(fw1.x * (fx1.x * inv_rms), fw1.y * (fx1.y * inv_rms));
                *reinterpret_cast<uint2*>(dst + d4) = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
                const float2 fv0 = __bfloat1622float2(b0), fv1 = __bfloat1622float2(b1);
                float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv1.x), fabsf(fv1.y)));
                amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
                const uint8_t s = detail_p17f_num::ue8m0_from_amax_fp8(amax);
                const float inv_s = detail_p17f_num::ue8m0_to_inv_float(s);
                const uint32_t q0 = detail_p17f_num::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.x * inv_s)));
                const uint32_t q1 = detail_p17f_num::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.y * inv_s)));
                const uint32_t q2 = detail_p17f_num::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.x * inv_s)));
                const uint32_t q3 = detail_p17f_num::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.y * inv_s)));
                *reinterpret_cast<uint32_t*>(fp8_row + d4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                if (grp_ln == 0) sc_row[b] = s;
            }
        }
    } else {
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        if (next_norm_dtype == ds41::pack::DTYPE_BF16) {
            const uint4* nw4 = reinterpret_cast<const uint4*>(next_norm_w);
            for (int i = tid; i < n8; i += 256) {
                const uint4 xv = sm4[i];
                const uint4 wv = __ldg(nw4 + i);
                const uint32_t xa[4] = {xv.x, xv.y, xv.z, xv.w};
                const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
                uint32_t oa[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[k]));
                    const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[k]));
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(fw.x * (fx.x * inv_rms), fw.y * (fx.y * inv_rms));
                    oa[k] = *reinterpret_cast<const uint32_t*>(&b2);
                }
                dst4[i] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
            }
        } else {
            const float* nw = static_cast<const float*>(next_norm_w);
            for (int d = tid; d < H; d += 256) {
                dst[d] = __float2bfloat16(__ldg(nw + d) * (__bfloat162float(sm_x[d]) * inv_rms));
            }
        }
    }
}

inline cudaError_t launch_dspark_ring_fused_mhc_epilogue(
    bool is_bf16_ag,
    const ds41::comm::GpuDirectRingControl* ctrl,
    const ds41::comm::GpuRingDevState* ds,
    uint64_t seq_lag,
    const float* self_f32,
    const __nv_bfloat16* h4_in,
    const float* hc_post,
    const float* hc_comb,
    const float* next_pre_mix,
    const void* next_norm_w,
    uint32_t next_norm_dtype,
    __nv_bfloat16* h4_out,
    float* out_rsqrt,
    __nv_bfloat16* x_out,
    uint8_t* act_fp8_out,
    uint8_t* act_sc_out,
    __nv_bfloat16* x_pre_out,
    int M, int B, int blk, int H, float eps,
    bool dedup_in,
    bool write_fp8,
    bool write_x_pre,
    cudaStream_t stream,
    int world = 4
) {
    if (M <= 0 || H != ds41::kHiddenSize || !ds41::comm::ring_world_supported(world)) return cudaErrorInvalidValue;
    auto dispatch_mode = [&](auto bf16_tag, auto world_tag) -> cudaError_t {
        constexpr bool B16 = decltype(bf16_tag)::value;
        constexpr int W = decltype(world_tag)::value;
        if (dedup_in) {
            dspark_ring_fused_mhc_epilogue_256t_kernel<B16, true, true, false, W><<<M, 256, 0, stream>>>(
                ctrl, ds, seq_lag, self_f32, h4_in, hc_post, hc_comb, next_pre_mix,
                next_norm_w, next_norm_dtype, h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out,
                nullptr, M, B, blk, H, eps);
        } else if (write_fp8) {
            dspark_ring_fused_mhc_epilogue_256t_kernel<B16, false, true, false, W><<<M, 256, 0, stream>>>(
                ctrl, ds, seq_lag, self_f32, h4_in, hc_post, hc_comb, next_pre_mix,
                next_norm_w, next_norm_dtype, h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out,
                nullptr, M, B, blk, H, eps);
        } else if (write_x_pre) {
            dspark_ring_fused_mhc_epilogue_256t_kernel<B16, false, false, true, W><<<M, 256, 0, stream>>>(
                ctrl, ds, seq_lag, self_f32, h4_in, hc_post, hc_comb, next_pre_mix,
                next_norm_w, next_norm_dtype, h4_out, out_rsqrt, x_out, nullptr, nullptr,
                x_pre_out, M, B, blk, H, eps);
        } else {
            dspark_ring_fused_mhc_epilogue_256t_kernel<B16, false, false, false, W><<<M, 256, 0, stream>>>(
                ctrl, ds, seq_lag, self_f32, h4_in, hc_post, hc_comb, next_pre_mix,
                next_norm_w, next_norm_dtype, h4_out, out_rsqrt, x_out, nullptr, nullptr,
                nullptr, M, B, blk, H, eps);
        }
        return cudaPeekAtLastError();
    };
    return ds41::comm::ring_dispatch_world(world, [&](auto w) -> cudaError_t {
        return is_bf16_ag ? dispatch_mode(std::true_type{}, w) : dispatch_mode(std::false_type{}, w);
    });
}

#ifndef DS41_DSPARK_P17F_ENGINE_ONLY
// Only the first member is copied to the device. Keep the resident head with
// its runtime across graph replays, including when metadata fusion is off.
struct DsparkHostState {
    DsparkCoalescedMetaSlab slab;
    p37d::ProposalHead packed7;
    const float* packed_scale = nullptr;
    size_t packed7_bytes = 0; // allocations behind packed7.tiles and packed7.draft5
    size_t draft5_bytes  = 0;

    void release_packed7() {
        if (packed7.draft5) cudaFree(const_cast<p37d::Draft5Tile*>(packed7.draft5));
        if (packed7.tiles) cudaFree(const_cast<p37d::Tile*>(packed7.tiles));
        packed7 = {};
        packed_scale = nullptr;
        packed7_bytes = draft5_bytes = 0;
    }
};
static_assert(offsetof(DsparkHostState, slab) == 0);

// One-time conversion before graph capture. The raw pointer may alias
// cert_int8_head and is never written to or retained by this state.
template<int = 0>
__global__ void pack_draft5_kernel(const int8_t* raw, p37d::Draft5Tile* dst, unsigned lanes) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= lanes) return;
    const uint4 w = reinterpret_cast<const uint4*>(raw)[i];
    p37d::pack_draft5_lane(reinterpret_cast<const int8_t*>(&w),dst[i/32],i%32);
}

// Pack the already quantized bytes once. Do not publish a view until the
// upload is complete, including for runtimes using a nonblocking stream.
inline cudaError_t prepare_packed7(DsparkHostState& state, const int8_t* raw,
                                   const float* scale, int n, int k,
                                   const bool want_draft5 = p37d::env_dspark_head_packed5()) {
    if (state.packed7.tiles || !raw || !scale || (uintptr_t(raw) & 15u) ||
        !p37d::can_launch_packed7(1,n,k,false,false))
        return cudaErrorInvalidValue;
    // want_draft5 is a snapshot. A captured proposal graph retains this choice for
    // the lifetime of the allocation. Packed5 needs the exact copy to rescore.
    const size_t bytes = size_t(n)*k;
    p37d::PackedHead h;
    try {
        std::vector<int8_t> host(bytes);
        const auto status = cudaMemcpy(host.data(),raw,bytes,cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) return status;
        if (!p37d::pack_head(host.data(),n,k,7,h) || (!want_draft5 && h.bytes() >= bytes)) return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaSuccess; // Optional compression. Retain the original.
    }
    void* storage = nullptr;
    auto status = cudaMalloc(&storage,h.bytes());
    if (status == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        return cudaSuccess;
    }
    if (status != cudaSuccess) return status;
    p37d::HeadView view;
    status = runtime::dspark_int8::upload_packed_head(h,storage,h.bytes(),view);
    p37d::Draft5Tile* draft = nullptr;
    if (status == cudaSuccess && want_draft5) {
        status = cudaMalloc(&draft, h.tiles.size()*sizeof(*draft));
        if (status == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            draft = nullptr;
            status = cudaSuccess; // still publish exact packed7
        } else if (status == cudaSuccess) {
            pack_draft5_kernel<><<<(bytes/16+127)/128,128>>>(raw,draft,unsigned(bytes/16));
            status = cudaGetLastError();
        }
    }
    if (status == cudaSuccess) status = cudaStreamSynchronize(nullptr);
    if (status != cudaSuccess) {
        if (draft) cudaFree(draft);
        cudaFree(storage);
        return status;
    }
    view.draft5 = draft;
    state.packed7 = {view};
    state.packed_scale = scale;
    state.packed7_bytes = h.bytes();
    state.draft5_bytes  = draft ? h.tiles.size()*sizeof(*draft) : 0u;
    return cudaSuccess;
}

// An owned, packed-only head can switch back to the original MMA/adapter
// path before graph capture. Recover the exact INT8 bytes, without re-quantizing.
template<int = 0>
__global__ void unpack_head7_kernel(p37d::HeadView view, uint4* raw) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= unsigned(view.rows)*view.cols/16) return;
    const auto w = p37d::decode_lane<7>(view,i/32,i%32);
    raw[i] = make_uint4(w.x,w.y,w.z,w.w);
}

inline cudaError_t restore_raw_head(p37d::HeadView view, const int8_t*& raw, cudaStream_t stream) {
    if (view.bits != 7 || !p37d::can_launch_packed7(1,view.rows,view.cols,false,false) ||
        !view.tiles || !view.low || !view.seventh || !view.patches) return cudaErrorInvalidValue;
    const size_t bytes = size_t(view.rows)*view.cols;
    uint4* data = nullptr;
    auto status = cudaMalloc(&data,bytes);
    if (status != cudaSuccess) return status;
    unpack_head7_kernel<><<<(bytes/16+255)/256,256,0,stream>>>(view,data);
    status = cudaGetLastError();
    if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
    if (status != cudaSuccess) {
        cudaFree(data);
        return status;
    }
    raw = reinterpret_cast<const int8_t*>(data);
    return cudaSuccess;
}

// ============================================================================
// 4. Compact Asym-12 Wave-Parallel Markov Part + Parallel FinalPack
//    + 0-Stack-Frame Parallel Bayes-16 Scorer (100% 0-ULP Bit-Exact!)
// ============================================================================

inline constexpr bool kP37dRollout = p37d::kWarpRollout;

namespace detail_p17f {

// Two integer warp reductions replace five dependent compare/exchange
// rounds. Invalid lanes sort below -inf. Normalize signed zeros for the key,
// then fetch the actual winner to preserve the original float bits.
template<bool Race>
__device__ __forceinline__ bool redux_winner(float& score, float& value, int32_t& id, unsigned mask) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Clean input has already passed isfinite(). A tiny temperature can
    // generate a NaN race score (0 * inf), requiring the old comparison tree.
    if constexpr (Race) {
        if (__any_sync(mask, id >= 0 && isnan(score))) return false;
    }
    const int key = ds41::p37d::score_key(__float_as_uint(score), id);
    const int best = __reduce_max_sync(mask, key);
    const int winner = __reduce_min_sync(mask, key == best ? id : 2147483647);
    const unsigned winners = __ballot_sync(mask, id == winner && key == best);
    const int src = __ffs(winners) - 1;
    if constexpr (Race) score = __shfl_sync(mask, score, src);
    value = __shfl_sync(mask, value, src);
    id = winner;
    return true;
#else
    (void)score; (void)value; (void)id; (void)mask;
    return false;
#endif
}

template<bool Fast = kP37dRollout>
__device__ __forceinline__ void warp_argmax_step(
    float& v, int32_t& id, unsigned mask = 0xFFFFFFFFu
) {
    if constexpr (Fast) { if (redux_winner<false>(v, v, id, mask)) return; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov  = __shfl_xor_sync(mask, v, off);
        const int32_t oid = __shfl_xor_sync(mask, id, off);
        if (ds41::gumbel_top8::cand_better(ov, oid, v, id)) {
            v  = ov;
            id = oid;
        }
    }
}

template<bool Fast = kP37dRollout>
__device__ __forceinline__ void warp_argmax_race_step(
    float& s, float& v, int32_t& id, unsigned mask = 0xFFFFFFFFu
) {
    if constexpr (Fast) { if (redux_winner<true>(s, v, id, mask)) return; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   os  = __shfl_xor_sync(mask, s, off);
        const float   ov  = __shfl_xor_sync(mask, v, off);
        const int32_t oid = __shfl_xor_sync(mask, id, off);
        if (ds41::gumbel_top8::race_better(os, oid, s, id)) {
            s  = os;
            v  = ov;
            id = oid;
        }
    }
}

__device__ __forceinline__ void bitonic_cmp_swap_16(
    float& v, int32_t& id, int lane, int dist, bool dir_asc_for_lane
) {
    const float   ov  = __shfl_xor_sync(0xFFFFu, v, dist, 16);
    const int32_t oid = __shfl_xor_sync(0xFFFFu, id, dist, 16);
    const bool partner_hi = ((lane & dist) != 0);
    // Descending order by `cand_better`: smaller lane gets BETTER element when `!dir_asc_for_lane`
    const bool want_better = (partner_hi == dir_asc_for_lane);
    const bool other_better = ds41::gumbel_top8::cand_better(ov, oid, v, id);
    if (want_better ? other_better : (!other_better && (ov != v || oid != id))) {
        v  = ov;
        id = oid;
    }
}

// Parallel 16-lane bitonic sort in descending `cand_better(v, id)` order (10 shuffles, 0 SMEM!)
__device__ __forceinline__ void bitonic_sort_16_desc(
    float& v, int32_t& id, int lane
) {
    // Stage 1 (size 2)
    bitonic_cmp_swap_16(v, id, lane, 1, ((lane & 2) != 0));
    // Stage 2 (size 4)
    bitonic_cmp_swap_16(v, id, lane, 2, ((lane & 4) != 0));
    bitonic_cmp_swap_16(v, id, lane, 1, ((lane & 4) != 0));
    // Stage 3 (size 8)
    bitonic_cmp_swap_16(v, id, lane, 4, ((lane & 8) != 0));
    bitonic_cmp_swap_16(v, id, lane, 2, ((lane & 8) != 0));
    bitonic_cmp_swap_16(v, id, lane, 1, ((lane & 8) != 0));
    // Stage 4 (size 16, all descending -> dir_asc = false)
    bitonic_cmp_swap_16(v, id, lane, 8, false);
    bitonic_cmp_swap_16(v, id, lane, 4, false);
    bitonic_cmp_swap_16(v, id, lane, 2, false);
    bitonic_cmp_swap_16(v, id, lane, 1, false);
}

} // namespace detail_p17f

// Wave-Parallel Asym-12 Markov + Exact Top-K_LOCAL + Exact Cancellation-Free Residual LSE!
// Eliminates `sm_v[N_WARPS][BC_TILE][12]` (saves 35+ KB SMEM!), eliminates ALL serial Lane-0
// `topk_lse_push_unique<12>` and ALL 5-stage `topk_lse_merge<12>`!
//   - For B=1..8 (V_TILE=32): 1 wave per CTA on V_local=32304 (100% single-wave CTA-parallel extract!)
//   - For B=16  (V_TILE=16, N_WARPS=16): 3 waves per CTA, warp `wid=bi` owns batch item `bi`
//     100% independently in parallel with ZERO `__syncthreads()` inside the Top-12 extract!
template <int BC_TILE, int N_WARPS, int V_TILE, int MAX_D_MK, int K_LOCAL, bool MK_INT8 = false,
          int K_CLEAN_HYB = K_LOCAL, int K_RACE_HYB = 0, bool Fast = kP37dRollout, bool KEEP = false>
__global__ __launch_bounds__(N_WARPS * 32, 1)
void dspark_markov_asym_p17f_part_kernel(
    const float* __restrict__ base_logits,        // [bc * base_stride, V_local]
    const int32_t* __restrict__ prev_toks,        // [bc]
    const __nv_bfloat16* __restrict__ mk_embed,   // [V_emb, D_mk] BF16
    int mk_embed_rows,
    const __nv_bfloat16* __restrict__ mk_head,    // [V_head, D_mk] BF16
    int mk_head_rows,
    const float* __restrict__ temps,              // [bc] (nullable -> inv_t = 1.0f)
    ds41::gumbel_top8::RankTop12LseCand* __restrict__ part_top12, // [bc, n_ctas]
    float* __restrict__ draft_logits_out,         // [bc * K, V_local] (nullable)
    int bc, int K, int j, int V_local, int vocab_off, int D_mk, int n_ctas,
    float base_scale = 1.0f,
    float mk_scale = 1.0f,
    int base_stride = -1,
    int j_base = -1,
    const float* __restrict__ base_scale_vec = nullptr,
    const __nv_bfloat16* __restrict__ res16_u = nullptr,
    const float* __restrict__ res16_h = nullptr,
    const float* __restrict__ res16_lam = nullptr,
    const int8_t* __restrict__ mk_head_i8 = nullptr,
    const float* __restrict__ mk_head_sc = nullptr,
    const float* __restrict__ mk_scale_vec = nullptr,
    const uint64_t* __restrict__ seeds = nullptr,
    const uint64_t* __restrict__ seq_pos_base = nullptr,
    int mk_keep_rows = kMkKeepAll                 // KEEP: rows per CTA that stay in L2 for the next depth
) {
    static_assert(MAX_D_MK == 256 || MAX_D_MK == 512, "MAX_D_MK must be 256 or 512");
    static_assert(K_LOCAL >= 1 && K_LOCAL <= ds41::gumbel_top8::kAsymMaxRankCands,
                  "K_LOCAL must be in [1, 12]");
    static_assert(K_RACE_HYB >= 0 && (K_RACE_HYB == 0 || (K_CLEAN_HYB >= 1 && (K_CLEAN_HYB + K_RACE_HYB) <= ds41::gumbel_top8::kAsymMaxRankCands)),
                  "Hybrid K_CLEAN_HYB + K_RACE_HYB must be in [1, 12]");
    static_assert(V_TILE == 16 || V_TILE == 32, "V_TILE must be 16 or 32");
    static_assert(N_WARPS >= BC_TILE || BC_TILE == 16, "Requires N_WARPS >= BC_TILE");
    constexpr int THREADS    = N_WARPS * 32;
    constexpr int V_STRIDE   = V_TILE + 1;
    constexpr int CHUNKS     = MAX_D_MK / 256;
    constexpr int K_HYB_TOT  = (K_RACE_HYB > 0) ? (K_CLEAN_HYB + K_RACE_HYB) : K_LOCAL;
    constexpr int K_STORE    = (K_HYB_TOT > K_LOCAL) ? K_HYB_TOT : K_LOCAL;

    const int b_tile = static_cast<int>(blockIdx.y) * BC_TILE;
    const int cta    = static_cast<int>(blockIdx.x);
    if (b_tile >= bc || cta >= n_ctas) return;
    const int bc_cur = min(BC_TILE, bc - b_tile);

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float    sm_emb_f[BC_TILE][CHUNKS][8][32];
    __shared__ float    sm_mk[N_WARPS][BC_TILE][V_STRIDE];
    // ONLY ONE Top-K_STORE per batch item per CTA (<= 1.5 KB at BC_TILE=16!)
    __shared__ float    sm_top_v[BC_TILE][K_STORE];
    __shared__ int32_t  sm_top_id[BC_TILE][K_STORE];
    __shared__ float    sm_res_max[BC_TILE];
    __shared__ float    sm_res_sum[BC_TILE];
    // Tiny scratch for multi-warp block reduction when BC_TILE <= 8
    __shared__ float    sm_w_v[N_WARPS];
    __shared__ float    sm_residual_max; // independent of next slot's warp winners
    __shared__ float    sm_w_rv[N_WARPS];
    __shared__ int32_t  sm_w_id[N_WARPS];
    __shared__ float    sm_w_sum[N_WARPS];
    __shared__ size_t   sm_row_off[BC_TILE];
    __shared__ size_t   sm_out_off[BC_TILE];
    __shared__ float    sm_bscale[BC_TILE];
    __shared__ float    sm_mscale[BC_TILE];
    __shared__ float    sm_inv_t[BC_TILE];
    __shared__ double   sm_inv_t_d[BC_TILE];
    __shared__ uint64_t sm_seed[BC_TILE];
    __shared__ uint64_t sm_seq_pos[BC_TILE];
    __shared__ uint8_t  sm_do_hyb[BC_TILE];
    __shared__ float    sm_res16_h[BC_TILE][ds41::res16::kRank];
    __shared__ float    sm_res16_lam[BC_TILE];
    __shared__ uint8_t  sm_valid[BC_TILE];
    __shared__ uint32_t sm_any_res16;

    const int n8 = D_mk >> 3;
    // A zero stride broadcasts the non-autoregressive body row to both histories.
    const int eff_base_stride = BC_TILE == 2 ? 0 : (base_stride > 0 ? base_stride : K);
    const int eff_j_base      = (j_base >= 0) ? j_base : j;
    const bool unit_scales = (base_scale_vec == nullptr && mk_scale_vec == nullptr && base_scale == 1.0f && mk_scale == 1.0f);
    const int head_off = (mk_head_rows <= V_local && vocab_off > 0) ? 0 : vocab_off;
    const float neg_inf = -static_cast<float>(INFINITY);
    const bool res16_args_ok = (res16_u != nullptr && res16_h != nullptr && res16_lam != nullptr);

    if (tid == 0) sm_any_res16 = 0u;
    __syncthreads();

    if (tid < BC_TILE) {
        if (tid < bc_cur) {
            const int gbi = b_tile + tid;
            const int ptok = prev_toks[gbi];
            sm_valid[tid]   = (ptok >= 0 && ptok < mk_embed_rows && D_mk <= MAX_D_MK) ? 1u : 0u;
            sm_row_off[tid] = static_cast<size_t>(gbi * eff_base_stride + eff_j_base) * static_cast<size_t>(V_local);
            sm_out_off[tid] = static_cast<size_t>(gbi * K + j) * static_cast<size_t>(V_local);
            const int request = BC_TILE == 2 ? 0 : gbi;
            sm_bscale[tid]  = (base_scale_vec != nullptr) ? __ldg(base_scale_vec + request) : base_scale;
            sm_mscale[tid]  = (mk_scale_vec   != nullptr) ? __ldg(mk_scale_vec   + request) : mk_scale;
            const float temp_i = (temps != nullptr) ? __ldg(temps + gbi) : 0.0f;
            sm_inv_t[tid]   = (temps != nullptr)
                ? ds41::gumbel_top8::gt8_effective_inv_t(temp_i)
                : 1.0f;
            const bool pos_t_i = isfinite(temp_i) && (temp_i > 0.0f);
            sm_inv_t_d[tid] = pos_t_i ? (1.0 / static_cast<double>(temp_i)) : 1.0;
            sm_seed[tid]    = (seeds != nullptr) ? __ldg(seeds + gbi) : 0ULL;
            sm_seq_pos[tid] = ((seq_pos_base != nullptr) ? __ldg(seq_pos_base + gbi) : 0ULL) + static_cast<uint64_t>(j);
            sm_do_hyb[tid]  = (K_RACE_HYB > 0 && seeds != nullptr && seq_pos_base != nullptr && pos_t_i) ? 1u : 0u;
            const float rlam = res16_args_ok ? __ldg(res16_lam + gbi) : 0.0f;
            sm_res16_lam[tid] = rlam;
            if (rlam != 0.0f) atomicOr(&sm_any_res16, 1u);
            #pragma unroll
            for (int k = 0; k < K_STORE; ++k) {
                sm_top_v[tid][k]  = neg_inf;
                sm_top_id[tid][k] = -1;
            }
            sm_res_max[tid] = neg_inf;
            sm_res_sum[tid] = 0.0f;
        } else {
            sm_valid[tid]   = 0u;
            sm_bscale[tid]  = base_scale;
            sm_mscale[tid]  = mk_scale;
            sm_inv_t[tid]   = 1.0f;
            sm_inv_t_d[tid] = 1.0;
            sm_seed[tid]    = 0ULL;
            sm_seq_pos[tid] = 0ULL;
            sm_do_hyb[tid]  = 0u;
            sm_res16_lam[tid] = 0.0f;
        }
    }
    if (res16_args_ok) {
        for (int u = tid; u < BC_TILE * ds41::res16::kRank; u += THREADS) {
            const int bi = u >> 4;
            const int r  = u & 15;
            sm_res16_h[bi][r] = (bi < bc_cur)
                ? __ldg(res16_h + static_cast<size_t>(b_tile + bi) * ds41::res16::kRank + r)
                : 0.0f;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int ch = 0; ch < CHUNKS; ++ch) {
        for (int u = tid; u < BC_TILE * 32; u += THREADS) {
            const int bi = u >> 5;
            const int d8 = u & 31;
            const int d8_g = ch * 32 + d8;
            uint4 ev = make_uint4(0u, 0u, 0u, 0u);
            if (bi < bc_cur && d8_g < n8 && sm_valid[bi]) {
                const int ptok = prev_toks[b_tile + bi];
                const uint4* emb_u4 = reinterpret_cast<const uint4*>(
                    mk_embed + static_cast<size_t>(ptok) * D_mk);
                ev = __ldg(emb_u4 + d8_g);
            }
            const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.x));
            const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.y));
            const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.z));
            const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.w));
            sm_emb_f[bi][ch][0][d8] = p0.x;
            sm_emb_f[bi][ch][1][d8] = p0.y;
            sm_emb_f[bi][ch][2][d8] = p1.x;
            sm_emb_f[bi][ch][3][d8] = p1.y;
            sm_emb_f[bi][ch][4][d8] = p2.x;
            sm_emb_f[bi][ch][5][d8] = p2.y;
            sm_emb_f[bi][ch][6][d8] = p3.x;
            sm_emb_f[bi][ch][7][d8] = p3.y;
        }
    }
    __syncthreads();

    float e1[CHUNKS][8];
    if constexpr (BC_TILE == 1) {
        #pragma unroll
        for (int ch = 0; ch < CHUNKS; ++ch) {
            e1[ch][0] = sm_emb_f[0][ch][0][lane]; e1[ch][1] = sm_emb_f[0][ch][1][lane];
            e1[ch][2] = sm_emb_f[0][ch][2][lane]; e1[ch][3] = sm_emb_f[0][ch][3][lane];
            e1[ch][4] = sm_emb_f[0][ch][4][lane]; e1[ch][5] = sm_emb_f[0][ch][5][lane];
            e1[ch][6] = sm_emb_f[0][ch][6][lane]; e1[ch][7] = sm_emb_f[0][ch][7][lane];
        }
    }

    const uint64_t ef = ds41::runtime::dspark_int8::evict_first_pol();
    const uint64_t el = ds41::runtime::dspark_int8::evict_last_pol();

    const int total_tiles = (V_local + V_TILE - 1) / V_TILE;
    const int t_start = (cta * total_tiles) / n_ctas;
    const int t_end   = ((cta + 1) * total_tiles) / n_ctas;
    const bool has_res16 = (sm_any_res16 != 0u);
    float r16_h0[ds41::res16::kRank];
    if constexpr (BC_TILE == 1) {
        if (has_res16) {
            #pragma unroll
            for (int r = 0; r < ds41::res16::kRank; ++r) r16_h0[r] = sm_res16_h[0][r];
        }
    }

    // Synchronous wave loop: 1 wave for B=1..8 (V_local=32304), 3 waves for B=16!
    for (int t_wave = t_start; t_wave < t_end; t_wave += N_WARPS) {
        const int tile = t_wave + wid;
        const bool tile_ok = (tile < t_end);
        const int v_base = tile * V_TILE;
        const int r_lim  = tile_ok ? min(V_TILE, V_local - v_base) : 0;
        uint64_t wpol = el; // of the weights: a cache hint only
        if constexpr (KEEP) wpol = (tile - t_start) < mk_keep_rows / V_TILE ? el : ef;

        // Phase A: 2-row interleaved coalesced `mk_head` dot products
        if (tile_ok) {
            int r = 0;
            for (; r + 1 < r_lim; r += 2) {
                const int vrow0 = v_base + r;
                const int vrow1 = vrow0 + 1;
                const int hrow0 = head_off + vrow0;
                const int hrow1 = hrow0 + 1;
                float dot0[BC_TILE], dot1[BC_TILE];
                #pragma unroll
                for (int bi = 0; bi < BC_TILE; ++bi) {
                    dot0[bi] = 0.0f;
                    dot1[bi] = 0.0f;
                }
                #pragma unroll
                for (int ch = 0; ch < CHUNKS; ++ch) {
                    const int d8_g = ch * 32 + lane;
                    const bool lane_ok = (d8_g < n8);
                    float2 a0, a1, a2, a3, b0, b1, b2, b3;
                    if constexpr (MK_INT8) {
                        const uint2 hv0 = (vrow0 < V_local && lane_ok)
                            ? ds41::runtime::dspark_int8::ld_u2_evict(
                                  reinterpret_cast<const uint2*>(mk_head_i8 + static_cast<size_t>(vrow0) * D_mk) + d8_g, wpol)
                            : make_uint2(0u, 0u);
                        const uint2 hv1 = (vrow1 < V_local && lane_ok)
                            ? ds41::runtime::dspark_int8::ld_u2_evict(
                                  reinterpret_cast<const uint2*>(mk_head_i8 + static_cast<size_t>(vrow1) * D_mk) + d8_g, wpol)
                            : make_uint2(0u, 0u);
                        ds41::runtime::dspark_int8::unpack_i8x8_to_float2x4(hv0, a0, a1, a2, a3);
                        ds41::runtime::dspark_int8::unpack_i8x8_to_float2x4(hv1, b0, b1, b2, b3);
                    } else {
                        const uint4 hv0 = (hrow0 < mk_head_rows && lane_ok)
                            ? ds41::runtime::dspark_int8::ld_u4_evict(
                                  reinterpret_cast<const uint4*>(mk_head + static_cast<size_t>(hrow0) * D_mk) + d8_g, wpol)
                            : make_uint4(0u, 0u, 0u, 0u);
                        const uint4 hv1 = (hrow1 < mk_head_rows && lane_ok)
                            ? ds41::runtime::dspark_int8::ld_u4_evict(
                                  reinterpret_cast<const uint4*>(mk_head + static_cast<size_t>(hrow1) * D_mk) + d8_g, wpol)
                            : make_uint4(0u, 0u, 0u, 0u);
                        a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.x));
                        a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.y));
                        a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.z));
                        a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.w));
                        b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.x));
                        b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.y));
                        b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.z));
                        b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.w));
                    }

                    if constexpr (BC_TILE == 1) {
                        float d0 = dot0[0], d1 = dot1[0];
                        d0 = fmaf(e1[ch][0], a0.x, d0); d1 = fmaf(e1[ch][0], b0.x, d1);
                        d0 = fmaf(e1[ch][1], a0.y, d0); d1 = fmaf(e1[ch][1], b0.y, d1);
                        d0 = fmaf(e1[ch][2], a1.x, d0); d1 = fmaf(e1[ch][2], b1.x, d1);
                        d0 = fmaf(e1[ch][3], a1.y, d0); d1 = fmaf(e1[ch][3], b1.y, d1);
                        d0 = fmaf(e1[ch][4], a2.x, d0); d1 = fmaf(e1[ch][4], b2.x, d1);
                        d0 = fmaf(e1[ch][5], a2.y, d0); d1 = fmaf(e1[ch][5], b2.y, d1);
                        d0 = fmaf(e1[ch][6], a3.x, d0); d1 = fmaf(e1[ch][6], b3.x, d1);
                        d0 = fmaf(e1[ch][7], a3.y, d0); d1 = fmaf(e1[ch][7], b3.y, d1);
                        dot0[0] = d0; dot1[0] = d1;
                    } else {
                        #pragma unroll
                        for (int bi = 0; bi < BC_TILE; ++bi) {
                            const float f0 = sm_emb_f[bi][ch][0][lane];
                            const float f1 = sm_emb_f[bi][ch][1][lane];
                            const float f2 = sm_emb_f[bi][ch][2][lane];
                            const float f3 = sm_emb_f[bi][ch][3][lane];
                            const float f4 = sm_emb_f[bi][ch][4][lane];
                            const float f5 = sm_emb_f[bi][ch][5][lane];
                            const float f6 = sm_emb_f[bi][ch][6][lane];
                            const float f7 = sm_emb_f[bi][ch][7][lane];
                            float d0 = dot0[bi], d1 = dot1[bi];
                            d0 = fmaf(f0, a0.x, d0); d1 = fmaf(f0, b0.x, d1);
                            d0 = fmaf(f1, a0.y, d0); d1 = fmaf(f1, b0.y, d1);
                            d0 = fmaf(f2, a1.x, d0); d1 = fmaf(f2, b1.x, d1);
                            d0 = fmaf(f3, a1.y, d0); d1 = fmaf(f3, b1.y, d1);
                            d0 = fmaf(f4, a2.x, d0); d1 = fmaf(f4, b2.x, d1);
                            d0 = fmaf(f5, a2.y, d0); d1 = fmaf(f5, b2.y, d1);
                            d0 = fmaf(f6, a3.x, d0); d1 = fmaf(f6, b3.x, d1);
                            d0 = fmaf(f7, a3.y, d0); d1 = fmaf(f7, b3.y, d1);
                            dot0[bi] = d0; dot1[bi] = d1;
                        }
                    }
                }
                if constexpr (MK_INT8) {
                    if (vrow0 < V_local) {
                        const float sc0 = ds41::runtime::dspark_int8::ld_f32_evict(mk_head_sc + vrow0, wpol);
                        ds41::runtime::dspark_int8::warp_halving_reduce_to_smem<BC_TILE, V_STRIDE, true>(
                            dot0, sm_mk[wid], r, lane, bc_cur, sc0);
                    } else if (lane < bc_cur) {
                        sm_mk[wid][lane][r] = 0.0f;
                    }
                    if (vrow1 < V_local) {
                        const float sc1 = ds41::runtime::dspark_int8::ld_f32_evict(mk_head_sc + vrow1, wpol);
                        ds41::runtime::dspark_int8::warp_halving_reduce_to_smem<BC_TILE, V_STRIDE, true>(
                            dot1, sm_mk[wid], r + 1, lane, bc_cur, sc1);
                    } else if (lane < bc_cur) {
                        sm_mk[wid][lane][r + 1] = 0.0f;
                    }
                } else {
                    if (hrow0 < mk_head_rows) {
                        ds41::runtime::dspark_int8::warp_halving_reduce_to_smem<BC_TILE, V_STRIDE>(
                            dot0, sm_mk[wid], r, lane, bc_cur);
                    } else if (lane < bc_cur) {
                        sm_mk[wid][lane][r] = 0.0f;
                    }
                    if (hrow1 < mk_head_rows) {
                        ds41::runtime::dspark_int8::warp_halving_reduce_to_smem<BC_TILE, V_STRIDE>(
                            dot1, sm_mk[wid], r + 1, lane, bc_cur);
                    } else if (lane < bc_cur) {
                        sm_mk[wid][lane][r + 1] = 0.0f;
                    }
                }
            }
            if (r < r_lim) {
                const int vrow0 = v_base + r;
                const int hrow0 = head_off + vrow0;
                if (MK_INT8 ? (vrow0 < V_local) : (hrow0 < mk_head_rows)) {
                    float dot0[BC_TILE];
                    #pragma unroll
                    for (int bi = 0; bi < BC_TILE; ++bi) dot0[bi] = 0.0f;
                    #pragma unroll
                    for (int ch = 0; ch < CHUNKS; ++ch) {
                        const int d8_g = ch * 32 + lane;
                        float2 a0, a1, a2, a3;
                        if constexpr (MK_INT8) {
                            const uint2 hv0 = (d8_g < n8)
                                ? ds41::runtime::dspark_int8::ld_u2_evict(
                                      reinterpret_cast<const uint2*>(mk_head_i8 + static_cast<size_t>(vrow0) * D_mk) + d8_g, wpol)
                                : make_uint2(0u, 0u);
                            ds41::runtime::dspark_int8::unpack_i8x8_to_float2x4(hv0, a0, a1, a2, a3);
                        } else {
                            const uint4 hv0 = (d8_g < n8)
                                ? ds41::runtime::dspark_int8::ld_u4_evict(
                                      reinterpret_cast<const uint4*>(mk_head + static_cast<size_t>(hrow0) * D_mk) + d8_g, wpol)
                                : make_uint4(0u, 0u, 0u, 0u);
                            a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.x));
                            a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.y));
                            a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.z));
                            a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.w));
                        }
                        #pragma unroll
                        for (int bi = 0; bi < BC_TILE; ++bi) {
                            float d0 = dot0[bi];
                            d0 = fmaf(sm_emb_f[bi][ch][0][lane], a0.x, d0);
                            d0 = fmaf(sm_emb_f[bi][ch][1][lane], a0.y, d0);
                            d0 = fmaf(sm_emb_f[bi][ch][2][lane], a1.x, d0);
                            d0 = fmaf(sm_emb_f[bi][ch][3][lane], a1.y, d0);
                            d0 = fmaf(sm_emb_f[bi][ch][4][lane], a2.x, d0);
                            d0 = fmaf(sm_emb_f[bi][ch][5][lane], a2.y, d0);
                            d0 = fmaf(sm_emb_f[bi][ch][6][lane], a3.x, d0);
                            d0 = fmaf(sm_emb_f[bi][ch][7][lane], a3.y, d0);
                            dot0[bi] = d0;
                        }
                    }
                    if constexpr (MK_INT8) {
                        const float sc0 = ds41::runtime::dspark_int8::ld_f32_evict(mk_head_sc + vrow0, wpol);
                        ds41::runtime::dspark_int8::warp_halving_reduce_to_smem<BC_TILE, V_STRIDE, true>(
                            dot0, sm_mk[wid], r, lane, bc_cur, sc0);
                    } else {
                        ds41::runtime::dspark_int8::warp_halving_reduce_to_smem<BC_TILE, V_STRIDE>(
                            dot0, sm_mk[wid], r, lane, bc_cur);
                    }
                } else if (lane < bc_cur) {
                    sm_mk[wid][lane][r] = 0.0f;
                }
            }
            __syncwarp();
        }

        // Phase B: Coalesced `base_logits + mk` + Zero-Heap Parallel Wave Top-K & Residual LSE!
        if constexpr (V_TILE == 32) {
            const int v = v_base + lane;
            const int32_t gid = vocab_off + v;
            const bool v_ok = tile_ok && (lane < r_lim);

            // The paired C1 specialization reuses the same base logit in
            // addition to sharing both INT8 weight loads above.
            float shared_base = 0.f;
            if constexpr (BC_TILE == 2) {
                if (v_ok) shared_base = ds41::runtime::dspark_int8::ld_f32_evict(base_logits + sm_row_off[0] + v, ef);
            }
            // Compute `lv[0..BC_TILE-1]` into registers ONCE (ZERO extra SMEM!)
            float   reg_v[BC_TILE];
            int32_t reg_id[BC_TILE];
            #pragma unroll
            for (int bi = 0; bi < BC_TILE; ++bi) {
                if (bi < bc_cur && v_ok) {
                    const float base_v = BC_TILE == 2 ? shared_base :
                        ds41::runtime::dspark_int8::ld_f32_evict(base_logits + sm_row_off[bi] + v, ef);
                    const float mk_v   = sm_mk[wid][bi][lane];
                    float lv = unit_scales ? (base_v + mk_v) : fmaf(base_v, sm_bscale[bi], mk_v * sm_mscale[bi]);
                    if (has_res16) {
                        const float rlam = sm_res16_lam[bi];
                        if (rlam != 0.0f) {
                            if constexpr (BC_TILE == 1) {
                                lv = ds41::res16::res16_apply_f32(lv, res16_u, v, r16_h0, rlam);
                            } else {
                                lv = ds41::res16::res16_apply_f32(lv, res16_u, v, sm_res16_h[bi], rlam);
                            }
                        }
                    }
                    if (draft_logits_out != nullptr) {
                        draft_logits_out[sm_out_off[bi] + v] = lv;
                    }
                    if (isfinite(lv)) {
                        reg_v[bi]  = lv;
                        reg_id[bi] = gid;
                    } else {
                        reg_v[bi]  = neg_inf;
                        reg_id[bi] = -1;
                    }
                } else {
                    reg_v[bi]  = neg_inf;
                    reg_id[bi] = -1;
                }
            }

            // For each `bi`, perform parallel CTA-wide argmax rounds over `{prev} U {wave tokens}`!
            // On Wave 0 (99% of calls at B=1..8, 1 wave total!), prev is empty!
            const bool has_prev = (t_wave > t_start);
            #pragma unroll 1
            for (int bi = 0; bi < bc_cur; ++bi) {
                float   my_v  = reg_v[bi];
                int32_t my_id = reg_id[bi];
                const bool do_hyb_bi = (K_RACE_HYB > 0) && (sm_do_hyb[bi] != 0u);
                bool need_extract = true;
                float   pv  = neg_inf;
                int32_t pid = -1;

                if constexpr (K_RACE_HYB > 0) {
                    if (do_hyb_bi) {
                        pv  = (has_prev && wid == 0 && lane < K_HYB_TOT) ? sm_top_v[bi][lane]  : neg_inf;
                        pid = (has_prev && wid == 0 && lane < K_HYB_TOT) ? sm_top_id[bi][lane] : -1;
                        // 1. Clean Top-`K_CLEAN_HYB` rounds
                        #pragma unroll
                        for (int k = 0; k < K_CLEAN_HYB; ++k) {
                            float   cv  = my_v;
                            int32_t cid = my_id;
                            if (has_prev && ds41::gumbel_top8::cand_better(pv, pid, cv, cid)) {
                                cv = pv; cid = pid;
                            }
                            detail_p17f::warp_argmax_step<Fast>(cv, cid);
                            if (lane == 0) {
                                sm_w_v[wid]  = cv;
                                sm_w_id[wid] = cid;
                            }
                            __syncthreads();
                            if (wid == 0) {
                                float   bv  = (lane < N_WARPS) ? sm_w_v[lane]  : neg_inf;
                                int32_t bid = (lane < N_WARPS) ? sm_w_id[lane] : -1;
                                detail_p17f::warp_argmax_step<Fast>(bv, bid);
                                if (lane == 0) {
                                    sm_top_v[bi][k]  = bv;
                                    sm_top_id[bi][k] = bid;
                                }
                            }
                            __syncthreads();
                            const int32_t win_id = sm_top_id[bi][k];
                            if (win_id >= 0) {
                                if (my_id == win_id) { my_v = neg_inf; my_id = -1; }
                                if (has_prev && pid == win_id) { pv = neg_inf; pid = -1; }
                            }
                        }

                        // 2. Race Top-`K_RACE_HYB` rounds over remaining untaken tokens (exact causal Philox!)
                        const double   inv_t_d = sm_inv_t_d[bi];
                        const uint64_t seed_bi = sm_seed[bi];
                        const uint64_t spos_bi = sm_seq_pos[bi];
                        float my_s = (my_id >= 0)
                            ? ds41::gumbel_top8::hybrid_race_score_f32(
                                  my_v, inv_t_d, seed_bi, spos_bi, static_cast<uint32_t>(my_id))
                            : neg_inf;
                        float ps = (has_prev && pid >= 0)
                            ? ds41::gumbel_top8::hybrid_race_score_f32(
                                  pv, inv_t_d, seed_bi, spos_bi, static_cast<uint32_t>(pid))
                            : neg_inf;
                        #pragma unroll
                        for (int r = 0; r < K_RACE_HYB; ++r) {
                            float   cs  = my_s;
                            float   cv  = my_v;
                            int32_t cid = my_id;
                            if (has_prev && ds41::gumbel_top8::race_better(ps, pid, cs, cid)) {
                                cs = ps; cv = pv; cid = pid;
                            }
                            detail_p17f::warp_argmax_race_step<Fast>(cs, cv, cid);
                            if (lane == 0) {
                                sm_w_v[wid]  = cs;
                                sm_w_rv[wid] = cv;
                                sm_w_id[wid] = cid;
                            }
                            __syncthreads();
                            if (wid == 0) {
                                float   bs  = (lane < N_WARPS) ? sm_w_v[lane]  : neg_inf;
                                float   bv  = (lane < N_WARPS) ? sm_w_rv[lane] : neg_inf;
                                int32_t bid = (lane < N_WARPS) ? sm_w_id[lane] : -1;
                                detail_p17f::warp_argmax_race_step<Fast>(bs, bv, bid);
                                if (lane == 0) {
                                    sm_top_v[bi][K_CLEAN_HYB + r]  = bv;
                                    sm_top_id[bi][K_CLEAN_HYB + r] = bid;
                                }
                            }
                            __syncthreads();
                            const int32_t win_id = sm_top_id[bi][K_CLEAN_HYB + r];
                            if (win_id >= 0) {
                                if (my_id == win_id) { my_s = neg_inf; my_v = neg_inf; my_id = -1; }
                                if (has_prev && pid == win_id) { ps = neg_inf; pv = neg_inf; pid = -1; }
                            }
                        }
                    }
                }

                if (!do_hyb_bi) {
                    // Legacy exact clean Top-K_LOCAL path (ZERO Philox calls -> 0-ULP identical for T == 0!)
                    pv  = (has_prev && wid == 0 && lane < K_LOCAL) ? sm_top_v[bi][lane]  : neg_inf;
                    pid = (has_prev && wid == 0 && lane < K_LOCAL) ? sm_top_id[bi][lane] : -1;
                    if (has_prev) {
                        const float   kth_v  = sm_top_v[bi][K_LOCAL - 1];
                        const int32_t kth_id = sm_top_id[bi][K_LOCAL - 1];
                        const bool beat_any = (my_id >= 0) &&
                            ds41::gumbel_top8::cand_better(my_v, my_id, kth_v, kth_id);
                        // Broadcast the predicate without aliasing the winner scratch.
                        // Warp 0 can overwrite sm_w_id[0] before other warps read it.
                        need_extract = __syncthreads_or(beat_any) != 0;
                    }
                    if (need_extract) {
                        #pragma unroll
                        for (int k = 0; k < K_LOCAL; ++k) {
                            float   cv  = my_v;
                            int32_t cid = my_id;
                            if (has_prev && ds41::gumbel_top8::cand_better(pv, pid, cv, cid)) {
                                cv = pv; cid = pid;
                            }
                            detail_p17f::warp_argmax_step<Fast>(cv, cid);
                            if (lane == 0) {
                                sm_w_v[wid]  = cv;
                                sm_w_id[wid] = cid;
                            }
                            __syncthreads();
                            if (wid == 0) {
                                float   bv  = (lane < N_WARPS) ? sm_w_v[lane]  : neg_inf;
                                int32_t bid = (lane < N_WARPS) ? sm_w_id[lane] : -1;
                                detail_p17f::warp_argmax_step<Fast>(bv, bid);
                                if (lane == 0) {
                                    sm_top_v[bi][k]  = bv;
                                    sm_top_id[bi][k] = bid;
                                }
                            }
                            __syncthreads();
                            const int32_t win_id = sm_top_id[bi][k];
                            if (win_id >= 0) {
                                if (my_id == win_id) { my_v = neg_inf; my_id = -1; }
                                if (has_prev && pid == win_id) { pv = neg_inf; pid = -1; }
                            }
                        }
                    }
                }

                // Single CTA-parallel residual LSE reduction over ALL remaining untaken tokens (+ evicted pv)!
                const bool fold_prev = has_prev && need_extract;
                const float inv_t = sm_inv_t[bi];
                const float lx0 = (my_id >= 0) ? (my_v * inv_t) : neg_inf;
                const float lx1 = (fold_prev && pid >= 0) ? (pv * inv_t) : neg_inf;
                float lmax = fmaxf(lx0, lx1);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
                }
                if (lane == 0) sm_w_v[wid] = lmax;
                __syncthreads();
                if (wid == 0) {
                    float gm = (lane < N_WARPS) ? sm_w_v[lane] : neg_inf;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, off));
                    }
                    if (lane == 0) sm_residual_max = gm;
                }
                __syncthreads();
                const float gmax = sm_residual_max;
                if (isfinite(gmax)) {
                    float lsum = 0.0f;
                    if (my_id >= 0) {
                        const float dx = lx0 - gmax;
                        if (dx > -88.0f) lsum += expf(dx);
                    }
                    if (fold_prev && pid >= 0) {
                        const float dx = lx1 - gmax;
                        if (dx > -88.0f) lsum += expf(dx);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
                    }
                    if (lane == 0) sm_w_sum[wid] = lsum;
                    __syncthreads();
                    if (wid == 0) {
                        float gs = (lane < N_WARPS) ? sm_w_sum[lane] : 0.0f;
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            gs += __shfl_down_sync(0xFFFFFFFFu, gs, off);
                        }
                        if (lane == 0) {
                            float tm = sm_res_max[bi];
                            float ts = sm_res_sum[bi];
                            ds41::gumbel_top8::lse_merge_scaled(tm, ts, gmax, gs);
                            sm_res_max[bi] = tm;
                            sm_res_sum[bi] = ts;
                        }
                    }
                    __syncthreads();
                }
            }
        } else {
            // V_TILE == 16, BC_TILE == 16, N_WARPS == 16:
            // Step 1: Each warp computes `lv` for its 16-token tile across all `bc_cur` batch items
            //         and writes `lv` directly back into `sm_mk[wid][bi][l16]` (ZERO extra SMEM!)
            const int half = lane >> 4;
            const int l16  = lane & 15;
            const int v    = v_base + l16;
            const bool v_ok = tile_ok && (l16 < r_lim);

            #pragma unroll 1
            for (int bp = 0; bp < bc_cur; bp += 2) {
                const int bi = bp + half;
                const bool bi_ok = (bi < bc_cur);
                const bool active = bi_ok && v_ok;
                if (bi_ok) {
                    if (active) {
                        const float base_v = ds41::runtime::dspark_int8::ld_f32_evict(
                            base_logits + sm_row_off[bi] + v, ef);
                        const float mk_v = sm_mk[wid][bi][l16];
                        float lv = unit_scales ? (base_v + mk_v) : fmaf(base_v, sm_bscale[bi], mk_v * sm_mscale[bi]);
                        if (has_res16) {
                            const float rlam = sm_res16_lam[bi];
                            if (rlam != 0.0f) {
                                lv = ds41::res16::res16_apply_f32(lv, res16_u, v, sm_res16_h[bi], rlam);
                            }
                        }
                        if (draft_logits_out != nullptr) {
                            draft_logits_out[sm_out_off[bi] + v] = lv;
                        }
                        sm_mk[wid][bi][l16] = isfinite(lv) ? lv : neg_inf;
                    } else {
                        sm_mk[wid][bi][l16] = neg_inf;
                    }
                }
            }
            __syncthreads();

            // Step 2: ALL `bc_cur <= 16` batch items extract Top-K_LOCAL & Residual LSE
            //         100% IN PARALLEL (Warp `wid` exclusively owns batch item `bi = wid`!)
            //         ZERO `__syncthreads()` inside the entire Top-12 extract!
            if (wid < bc_cur) {
                const int bi = wid;
                const int wave_tiles = min(N_WARPS, t_end - t_wave);
                // 16 tiles x 16 tokens = 256 tokens -> 8 tokens per lane across 32 lanes!
                // Lane `lane` handles tile `t_loc = (lane >> 1)` (0..15)? No:
                // Let each lane take 8 elements: `e = 0..7`: `t_loc = e * 2 + (lane >> 4)`, `c_loc = lane & 15`!
                // Even cleaner: `idx = e * 32 + lane` -> `t_loc = idx >> 4`, `c_loc = idx & 15`!
                float   rv[8];
                int32_t rid[8];
                const float   kth_v  = sm_top_v[bi][K_LOCAL - 1];
                const int32_t kth_id = sm_top_id[bi][K_LOCAL - 1];
                const bool has_prev  = (t_wave > t_start);
                bool any_beat_lane = false;

                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int idx   = e * 32 + lane;
                    const int t_loc = idx >> 4; // 0..15
                    const int c_loc = idx & 15; // 0..15
                    if (t_loc < wave_tiles) {
                        const int gv = (t_wave + t_loc) * 16 + c_loc;
                        if (gv < V_local) {
                            const float lv = sm_mk[t_loc][bi][c_loc];
                            if (isfinite(lv)) {
                                rv[e]  = lv;
                                rid[e] = vocab_off + gv;
                                if (!has_prev || ds41::gumbel_top8::cand_better(lv, rid[e], kth_v, kth_id)) {
                                    any_beat_lane = true;
                                }
                            } else {
                                rv[e]  = neg_inf;
                                rid[e] = -1;
                            }
                        } else {
                            rv[e]  = neg_inf;
                            rid[e] = -1;
                        }
                    } else {
                        rv[e]  = neg_inf;
                        rid[e] = -1;
                    }
                }

                const bool do_hyb_bi = (K_RACE_HYB > 0) && (sm_do_hyb[bi] != 0u);
                float   pv  = neg_inf;
                int32_t pid = -1;
                bool did_extract = true;

                if constexpr (K_RACE_HYB > 0) {
                    if (do_hyb_bi) {
                        pv  = (has_prev && lane < K_HYB_TOT) ? sm_top_v[bi][lane]  : neg_inf;
                        pid = (has_prev && lane < K_HYB_TOT) ? sm_top_id[bi][lane] : -1;
                        #pragma unroll
                        for (int k = 0; k < K_CLEAN_HYB; ++k) {
                            float   cv  = pv;
                            int32_t cid = pid;
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                if (ds41::gumbel_top8::cand_better(rv[e], rid[e], cv, cid)) {
                                    cv = rv[e]; cid = rid[e];
                                }
                            }
                            detail_p17f::warp_argmax_step<Fast>(cv, cid);
                            if (lane == 0) {
                                sm_top_v[bi][k]  = cv;
                                sm_top_id[bi][k] = cid;
                            }
                            if (cid >= 0) {
                                if (pid == cid) { pv = neg_inf; pid = -1; }
                                #pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    if (rid[e] == cid) { rv[e] = neg_inf; rid[e] = -1; }
                                }
                            }
                        }

                        const double   inv_t_d = sm_inv_t_d[bi];
                        const uint64_t seed_bi = sm_seed[bi];
                        const uint64_t spos_bi = sm_seq_pos[bi];
                        float ps = (has_prev && pid >= 0)
                            ? ds41::gumbel_top8::hybrid_race_score_f32(
                                  pv, inv_t_d, seed_bi, spos_bi, static_cast<uint32_t>(pid))
                            : neg_inf;
                        float rs[8];
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            rs[e] = (rid[e] >= 0)
                                ? ds41::gumbel_top8::hybrid_race_score_f32(
                                      rv[e], inv_t_d, seed_bi, spos_bi, static_cast<uint32_t>(rid[e]))
                                : neg_inf;
                        }
                        #pragma unroll
                        for (int r = 0; r < K_RACE_HYB; ++r) {
                            float   cs  = ps;
                            float   cv  = pv;
                            int32_t cid = pid;
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                if (ds41::gumbel_top8::race_better(rs[e], rid[e], cs, cid)) {
                                    cs = rs[e]; cv = rv[e]; cid = rid[e];
                                }
                            }
                            detail_p17f::warp_argmax_race_step<Fast>(cs, cv, cid);
                            if (lane == 0) {
                                sm_top_v[bi][K_CLEAN_HYB + r]  = cv;
                                sm_top_id[bi][K_CLEAN_HYB + r] = cid;
                            }
                            if (cid >= 0) {
                                if (pid == cid) { ps = neg_inf; pv = neg_inf; pid = -1; }
                                #pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    if (rid[e] == cid) { rs[e] = neg_inf; rv[e] = neg_inf; rid[e] = -1; }
                                }
                            }
                        }
                    }
                }

                if (!do_hyb_bi) {
                    pv  = (has_prev && lane < K_LOCAL) ? sm_top_v[bi][lane]  : neg_inf;
                    pid = (has_prev && lane < K_LOCAL) ? sm_top_id[bi][lane] : -1;
                    did_extract = (!has_prev || (__any_sync(0xFFFFFFFFu, any_beat_lane) != 0));
                    if (did_extract) {
                        #pragma unroll
                        for (int k = 0; k < K_LOCAL; ++k) {
                            float   cv  = pv;
                            int32_t cid = pid;
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                if (ds41::gumbel_top8::cand_better(rv[e], rid[e], cv, cid)) {
                                    cv = rv[e]; cid = rid[e];
                                }
                            }
                            detail_p17f::warp_argmax_step<Fast>(cv, cid);
                            if (lane == 0) {
                                sm_top_v[bi][k]  = cv;
                                sm_top_id[bi][k] = cid;
                            }
                            if (cid >= 0) {
                                if (pid == cid) { pv = neg_inf; pid = -1; }
                                #pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    if (rid[e] == cid) { rv[e] = neg_inf; rid[e] = -1; }
                                }
                            }
                        }
                    }
                }

                // Warp-parallel residual LSE across all remaining untaken elements (0 `__syncthreads()`!)
                const bool fold_prev = has_prev && did_extract;
                const float inv_t = sm_inv_t[bi];
                float lmax = (fold_prev && pid >= 0) ? (pv * inv_t) : neg_inf;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (rid[e] >= 0) lmax = fmaxf(lmax, rv[e] * inv_t);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
                }
                if (isfinite(lmax)) {
                    float lsum = 0.0f;
                    if (fold_prev && pid >= 0) {
                        const float dx = pv * inv_t - lmax;
                        if (dx > -88.0f) lsum += expf(dx);
                    }
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (rid[e] >= 0) {
                            const float dx = rv[e] * inv_t - lmax;
                            if (dx > -88.0f) lsum += expf(dx);
                        }
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
                    }
                    if (lane == 0) {
                        float tm = sm_res_max[bi];
                        float ts = sm_res_sum[bi];
                        ds41::gumbel_top8::lse_merge_scaled(tm, ts, lmax, lsum);
                        sm_res_max[bi] = tm;
                        sm_res_sum[bi] = ts;
                    }
                }
            }
            if (t_wave + N_WARPS < t_end) __syncthreads();
        }
    }

    __syncthreads();

    if (tid < bc_cur) {
        const float inv_t = sm_inv_t[tid];
        const int k_out = (K_RACE_HYB > 0 && sm_do_hyb[tid] != 0u) ? K_HYB_TOT : K_LOCAL;
        ds41::gumbel_top8::RankTop12LseCand out;
        #pragma unroll
        for (int k = 0; k < ds41::gumbel_top8::kAsymMaxRankCands; ++k) {
            if (k < k_out) {
                out.v[k]  = sm_top_v[tid][k];
                out.id[k] = sm_top_id[tid][k];
            } else {
                out.v[k]  = neg_inf;
                out.id[k] = -1;
            }
        }
        const float tm = sm_res_max[tid];
        const float ts = sm_res_sum[tid];
        out.res_max    = tm;
        out.res_sum    = ts;
        out.res_lse    = ds41::gumbel_top8::lse_finalize_scaled(tm, ts);
        out.inv_t_used = inv_t;
        part_top12[static_cast<size_t>(b_tile + tid) * n_ctas + cta] = out;
    }
}

// 256-thread Parallel Final Pack (`<<<bc, 256>>>`)!
// Replaces 6-stage serial `topk_lse_merge<12>` (~27.6 us) with parallel argmax
// + single-pass parallel LSE merge (~3-4 us, 0-ULP!).
// When `K_RACE_HYB > 0` and `temp > 0`: merges `n_ctas` Hybrid `(K_CLEAN_HYB + K_RACE_HYB)`
// partial records into exact global `(TopClean-K_CLEAN_HYB U TopRace-K_RACE_HYB)` + exact residual LSE!
// When `K_RACE_HYB == 0` or `temp <= 0`: exact 0-ULP legacy clean `K_LOCAL` merge!
// With a RowMap the partial records count the rows of a smaller draft vocabulary. The output has token ids.
struct RowMap {
    const int32_t* row_ids; // row of the shard, ascending
    int            first_id; // of the shard
};
__device__ __forceinline__ int32_t token_of(int32_t id) { return id; }
__device__ __forceinline__ int32_t token_of(int32_t row, const RowMap& map) {
    return row < 0 ? row : map.first_id + map.row_ids[row];
}
template <int K_LOCAL, int K_CLEAN_HYB = K_LOCAL, int K_RACE_HYB = 0, bool Fast = kP37dRollout, class... Map>
__global__ __launch_bounds__(256, 2)
void dspark_asym_lse_final_pack_p17f_kernel(
    const ds41::gumbel_top8::RankTop12LseCand* __restrict__ part_top12, // [bc, n_ctas]
    ds41::gumbel_top8::RankTop12LseCand* __restrict__ out_top12,
    int bc, int n_ctas, int pack_offset,
    const uint64_t* __restrict__ seeds = nullptr,
    const uint64_t* __restrict__ seq_pos_base = nullptr,
    const float* __restrict__ temps = nullptr,
    int j = 0,
    Map... map
) {
    static_assert(K_LOCAL >= 1 && K_LOCAL <= ds41::gumbel_top8::kAsymMaxRankCands,
                  "K_LOCAL must be in [1, 12]");
    static_assert(K_RACE_HYB >= 0 && (K_RACE_HYB == 0 || (K_CLEAN_HYB >= 1 && (K_CLEAN_HYB + K_RACE_HYB) <= ds41::gumbel_top8::kAsymMaxRankCands)),
                  "Hybrid K_CLEAN_HYB + K_RACE_HYB must be in [1, 12]");
    static_assert(sizeof...(Map) == 0 || K_RACE_HYB == 0, "the race is keyed by the token id");
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc) return;
    const int tid  = static_cast<int>(threadIdx.x); // 256 threads = 8 warps
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = -static_cast<float>(INFINITY);

    const ds41::gumbel_top8::RankTop12LseCand* row = part_top12 + static_cast<size_t>(bi) * n_ctas;
    const float inv_t = (n_ctas > 0) ? row[0].inv_t_used : 1.0f;
    const float temp  = (temps != nullptr) ? __ldg(temps + bi) : 0.0f;
    const bool  pos_t = isfinite(temp) && (temp > 0.0f);
    const bool  do_hyb = (K_RACE_HYB > 0) && (seeds != nullptr) && (seq_pos_base != nullptr) && pos_t;

    constexpr int K_HYB_TOT = (K_RACE_HYB > 0) ? (K_CLEAN_HYB + K_RACE_HYB) : K_LOCAL;
    constexpr int K_IN_MAX  = (K_HYB_TOT > K_LOCAL) ? K_HYB_TOT : K_LOCAL;
    constexpr int SLOTS     = (K_IN_MAX * 64 + 255) / 256; // 1 for K<=4, 2 for K=8, 3 for K=12

    const int k_in        = do_hyb ? K_HYB_TOT : K_LOCAL;
    const int total_items = n_ctas * k_in;
    float   cv[SLOTS];
    int32_t cid[SLOTS];
    #pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int idx = tid + s * 256;
        if (idx < total_items) {
            const int c = idx / k_in;
            const int k = idx - c * k_in;
            const float   v  = row[c].v[k];
            const int32_t id = row[c].id[k];
            if (id >= 0 && isfinite(v)) {
                cv[s]  = v;
                cid[s] = id;
            } else {
                cv[s]  = neg_inf;
                cid[s] = -1;
            }
        } else {
            cv[s]  = neg_inf;
            cid[s] = -1;
        }
    }

    __shared__ float   sm_wv[8];
    __shared__ float   sm_wrv[8];
    __shared__ int32_t sm_wid[8];
    __shared__ float   sm_wsum[8];
    __shared__ float   sm_out_v[ds41::gumbel_top8::kAsymMaxRankCands];
    __shared__ int32_t sm_out_id[ds41::gumbel_top8::kAsymMaxRankCands];

    if constexpr (K_RACE_HYB > 0) {
        if (do_hyb) {
            // 1. Top-`K_CLEAN_HYB` clean rounds
            #pragma unroll
            for (int k = 0; k < K_CLEAN_HYB; ++k) {
                float   bv  = cv[0];
                int32_t bid = cid[0];
                #pragma unroll
                for (int s = 1; s < SLOTS; ++s) {
                    if (ds41::gumbel_top8::cand_better(cv[s], cid[s], bv, bid)) {
                        bv = cv[s]; bid = cid[s];
                    }
                }
                detail_p17f::warp_argmax_step<Fast>(bv, bid);
                if (lane == 0) {
                    sm_wv[wid]  = bv;
                    sm_wid[wid] = bid;
                }
                __syncthreads();
                if (wid == 0) {
                    float   gv  = (lane < 8) ? sm_wv[lane]  : neg_inf;
                    int32_t gid = (lane < 8) ? sm_wid[lane] : -1;
                    detail_p17f::warp_argmax_step<Fast>(gv, gid);
                    if (lane == 0) {
                        sm_out_v[k]  = gv;
                        sm_out_id[k] = gid;
                    }
                }
                __syncthreads();
                const int32_t win_id = sm_out_id[k];
                if (win_id >= 0) {
                    #pragma unroll
                    for (int s = 0; s < SLOTS; ++s) {
                        if (cid[s] == win_id) { cv[s] = neg_inf; cid[s] = -1; }
                    }
                }
            }

            // 2. Top-`K_RACE_HYB` race rounds over remaining untaken items
            const double   inv_t_d = 1.0 / static_cast<double>(temp);
            const uint64_t seed_bi = __ldg(seeds + bi);
            const uint64_t spos_bi = __ldg(seq_pos_base + bi) + static_cast<uint64_t>(j);
            float cs[SLOTS];
            #pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                cs[s] = (cid[s] >= 0)
                    ? ds41::gumbel_top8::hybrid_race_score_f32(
                          cv[s], inv_t_d, seed_bi, spos_bi, static_cast<uint32_t>(cid[s]))
                    : neg_inf;
            }
            #pragma unroll
            for (int r = 0; r < K_RACE_HYB; ++r) {
                float   bs  = cs[0];
                float   bv  = cv[0];
                int32_t bid = cid[0];
                #pragma unroll
                for (int s = 1; s < SLOTS; ++s) {
                    if (ds41::gumbel_top8::race_better(cs[s], cid[s], bs, bid)) {
                        bs = cs[s]; bv = cv[s]; bid = cid[s];
                    }
                }
                detail_p17f::warp_argmax_race_step<Fast>(bs, bv, bid);
                if (lane == 0) {
                    sm_wv[wid]  = bs;
                    sm_wrv[wid] = bv;
                    sm_wid[wid] = bid;
                }
                __syncthreads();
                if (wid == 0) {
                    float   gs  = (lane < 8) ? sm_wv[lane]  : neg_inf;
                    float   gv  = (lane < 8) ? sm_wrv[lane] : neg_inf;
                    int32_t gid = (lane < 8) ? sm_wid[lane] : -1;
                    detail_p17f::warp_argmax_race_step<Fast>(gs, gv, gid);
                    if (lane == 0) {
                        sm_out_v[K_CLEAN_HYB + r]  = gv;
                        sm_out_id[K_CLEAN_HYB + r] = gid;
                    }
                }
                __syncthreads();
                const int32_t win_id = sm_out_id[K_CLEAN_HYB + r];
                if (win_id >= 0) {
                    #pragma unroll
                    for (int s = 0; s < SLOTS; ++s) {
                        if (cid[s] == win_id) { cs[s] = neg_inf; cv[s] = neg_inf; cid[s] = -1; }
                    }
                }
            }
        }
    }

    if (!do_hyb) {
        // Legacy K_LOCAL parallel block-argmax rounds across 256 threads
        #pragma unroll
        for (int k = 0; k < K_LOCAL; ++k) {
            float   bv  = cv[0];
            int32_t bid = cid[0];
            #pragma unroll
            for (int s = 1; s < SLOTS; ++s) {
                if (ds41::gumbel_top8::cand_better(cv[s], cid[s], bv, bid)) {
                    bv = cv[s]; bid = cid[s];
                }
            }
            detail_p17f::warp_argmax_step<Fast>(bv, bid);
            if (lane == 0) {
                sm_wv[wid]  = bv;
                sm_wid[wid] = bid;
            }
            __syncthreads();
            if (wid == 0) {
                float   gv  = (lane < 8) ? sm_wv[lane]  : neg_inf;
                int32_t gid = (lane < 8) ? sm_wid[lane] : -1;
                detail_p17f::warp_argmax_step<Fast>(gv, gid);
                if (lane == 0) {
                    sm_out_v[k]  = gv;
                    sm_out_id[k] = gid;
                }
            }
            __syncthreads();
            const int32_t win_id = sm_out_id[k];
            if (win_id >= 0) {
                #pragma unroll
                for (int s = 0; s < SLOTS; ++s) {
                    if (cid[s] == win_id) { cv[s] = neg_inf; cid[s] = -1; }
                }
            }
        }
    }

    // Parallel exact residual LSE merge: all `n_ctas` partial `(res_max, res_sum)` + all untaken `cv[s]`!
    float r_max = neg_inf;
    float r_sum = 0.0f;
    if (tid < n_ctas) {
        r_max = row[tid].res_max;
        r_sum = row[tid].res_sum;
    }
    float lmax = (r_sum > 0.0f && isfinite(r_max)) ? r_max : neg_inf;
    #pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        if (cid[s] >= 0) lmax = fmaxf(lmax, cv[s] * inv_t);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }
    if (lane == 0) sm_wv[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float gm = (lane < 8) ? sm_wv[lane] : neg_inf;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, off));
        }
        if (lane == 0) sm_wv[0] = gm;
    }
    __syncthreads();
    const float gmax = sm_wv[0];

    float lsum = 0.0f;
    if (isfinite(gmax)) {
        if (r_sum > 0.0f && isfinite(r_max)) {
            const float d = r_max - gmax;
            if (d > -88.0f) lsum += r_sum * expf(d);
        }
        #pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            if (cid[s] >= 0) {
                const float d = cv[s] * inv_t - gmax;
                if (d > -88.0f) lsum += expf(d);
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    }
    if (lane == 0) sm_wsum[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float gs = (lane < 8) ? sm_wsum[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gs += __shfl_down_sync(0xFFFFFFFFu, gs, off);
        }
        if (lane == 0) {
            const int k_out = do_hyb ? K_HYB_TOT : K_LOCAL;
            ds41::gumbel_top8::RankTop12LseCand o;
            #pragma unroll
            for (int k = 0; k < ds41::gumbel_top8::kAsymMaxRankCands; ++k) {
                if (k < k_out) {
                    o.v[k]  = sm_out_v[k];
                    o.id[k] = token_of(sm_out_id[k], map...);
                } else {
                    o.v[k]  = neg_inf;
                    o.id[k] = -1;
                }
            }
            o.res_max    = isfinite(gmax) ? gmax : neg_inf;
            o.res_sum    = isfinite(gmax) ? gs   : 0.0f;
            o.res_lse    = ds41::gumbel_top8::lse_finalize_scaled(o.res_max, o.res_sum);
            o.inv_t_used = inv_t;
            out_top12[pack_offset + bi] = o;
        }
    }
}

__device__ __forceinline__ void publish_top8_step(
    const gumbel_top8::DsparkTop8Out& o, int j, int bc, int bi, int continuation_row,
    engram_dpf::DsparkStreamMailbox* mb, const DraftPublication* queued
) {
    if (bi != 0 || (bc != 1 && continuation_row < 0)) return;
    if (queued) {
        queued->publish(j, o);
    } else if (mb) {
        mb->tokens[j] = o.primary_id;
        mb->alt_tokens[j] = o.fork_alt_id;
        mb->alt2_tokens[j] = o.fork2_alt_id;
        __threadfence_system();
        asm volatile("st.release.sys.global.u32 [%0], %1;"
                     :: "l"(&mb->published_steps), "r"(uint32_t(j + 1)) : "memory");
    }
}

// 0-Stack-Frame Parallel Asymmetric 12+2+1+1 + < 4 KB Bayes-Optimal Top-16 Scorer
// + optional fused `DsparkStreamMailbox` publish (when `bc == 1 && stream_mb != nullptr`).
// 100% 0-ULP BIT-EXACT to `dspark_reduce_asym_top16_lse_pack_kernel` and CPU `pick_top16_lse`!
template <bool B2 = false, bool Fast = kP37dRollout>
__global__ __launch_bounds__(32, 4)
void dspark_reduce_asym_top16_lse_pack_p17f_kernel(
    const ds41::gumbel_top8::RankTop12LseCand* __restrict__ gathered_wxbc, // [world_size, bc]
    int world_size,
    const uint64_t* __restrict__ seeds,
    const uint64_t* __restrict__ seq_pos_base,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ conf_step,
    ds41::gumbel_top8::Top8SwitchConfig cfg,
    int j,
    ds41::gumbel_top8::DsparkTop8Out* __restrict__ out_all,
    int32_t* __restrict__ out_prev_toks,
    int bc,
    int pack_offset,
    ds41::engram_dpf::DsparkStreamMailbox* __restrict__ stream_mb = nullptr,
    const uint16_t* b2_weights = nullptr, const float* b2_ctx = nullptr, int b2_stride = 0,
    const DraftPublication* queued = nullptr,
    int continuation_row = -1
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc) return;
    // Keep primary output and mailbox indices unchanged. Only the second
    // history writes beyond K, including on the slow reducer path.
    if (continuation_row >= 0 && bi == 1) {
        pack_offset = continuation_row - bi;
        stream_mb = nullptr;
        queued = nullptr;
    }
    const int lane = static_cast<int>(threadIdx.x);

    using namespace ds41::gumbel_top8;
    using namespace ds41::top16_bayes;

    const float neg_inf_f = -static_cast<float>(INFINITY);
    const double neg_inf_d = gt8_neg_inf();

    const int w = (world_size > kTop8Ranks) ? kTop8Ranks : ((world_size > 0) ? world_size : 1);
    const uint64_t seed    = seeds ? __ldg(seeds + bi) : 0ULL;
    const uint64_t seq_pos = (seq_pos_base ? __ldg(seq_pos_base + bi) : 0ULL) + static_cast<uint64_t>(j);
    const float    temp    = temps ? __ldg(temps + bi) : 0.0f;
    const float    top_p   = top_ps ? __ldg(top_ps + bi) : 1.0f;
    const float    conf_j  = conf_step ? __ldg(conf_step + bi) : -1.0f;

    const bool has_pos_t = gt8_isfinite_f32(temp) && (temp > 0.0f);
    const bool use_b2 = B2 && temp == 1.f && w == 4 && !cfg.hybrid_toprace;
    const bool use_bayes = (!use_b2) && cfg.bayes_top16 && !cfg.conditional_top2;
    const bool shared_gumbel_on = cfg.enabled && has_pos_t;
    const bool want_any_fast = (w == 4 || w == 1);

    // Check fast Asym 12+2+1+1 (or W=1 top-12) invariant across lanes in 1 cycle:
    // Every rank r in 0..w-1 has NO valid entries beyond its Asym quota `{12, 2, 1, 1}`!
    bool asym_quota_ok = want_any_fast;
    if (want_any_fast && w == 4) {
        // Lanes 0..9 check r=1 k=2..11; lanes 10..20 check r=2 k=1..11; lanes 21..31 check r=3 k=1..11!
        bool extra_valid = false;
        if (lane < 10) {
            const int k = 2 + lane;
            const auto& rk = gathered_wxbc[static_cast<size_t>(1) * bc + bi];
            extra_valid = (rk.id[k] >= 0 && isfinite(rk.v[k]));
        } else if (lane < 21) {
            const int k = 1 + (lane - 10);
            const auto& rk = gathered_wxbc[static_cast<size_t>(2) * bc + bi];
            extra_valid = (rk.id[k] >= 0 && isfinite(rk.v[k]));
        } else {
            const int k = 1 + (lane - 21);
            const auto& rk = gathered_wxbc[static_cast<size_t>(3) * bc + bi];
            extra_valid = (rk.id[k] >= 0 && isfinite(rk.v[k]));
        }
        if (__any_sync(0xFFFFFFFFu, extra_valid) != 0) {
            asym_quota_ok = false;
        }
    }

    __shared__ Top8Cand sm_cands[kTop16MaxCands];
    __shared__ int32_t  sm_pool_id[kHybridMaxPoolSize];
    __shared__ union {
        double evict_exp[kHybridMaxPoolSize];
        struct {
            double s_real[kTop16MaxCands];
            double w[kTop16MaxCands];
        } anal;
    } sm_d;
    __shared__ double   sm_g64[kTop16MaxCands];
    __shared__ double   sm_wi[kNumClasses];
    __shared__ double   sm_rlse[kTop8Ranks + 1];
    __shared__ double   sm_rexp[kTop8Ranks + 1];
    __shared__ float    sm_vals_b[kNumCands];
    __shared__ float    sm_g_b[kNumCands];
    __shared__ float    sm_s[kNumCands];
    __shared__ float    sm_p[kNumCands];
    __shared__ float    sm_w_att[kNumCands];
    __shared__ union {
        float h1_pool[kNumCands][12];
        struct {
            float    pool_logit[kHybridMaxPoolSize];
            int32_t  pool_id[kHybridMaxPoolSize];
            float    race_s[kHybridMaxPoolSize];
            uint8_t  taken[kHybridMaxPoolSize];
        } fb;
    } sm_work;
    __shared__ float    sm_p_max[6];
    __shared__ float    sm_p_mean[6];
    __shared__ float    sm_logits[kNumClasses];
    __shared__ float    sm_pi[kNumClasses];
    __shared__ double   sm_tail_lse;
    __shared__ double   sm_full_lse;
    __shared__ float    sm_res_lse_f;
    __shared__ float    sm_res_gap;
    __shared__ float    sm_gap12;
    __shared__ float    sm_depth_n;
    __shared__ float    sm_ent_n;
    __shared__ float    sm_conf_eff;
    __shared__ float    sm_g_max;
    __shared__ float    sm_max_s;
    __shared__ float    sm_second_s;
    __shared__ int32_t  sm_max_s_idx;
    __shared__ float    sm_inv_w;
    __shared__ int32_t  sm_n_valid;

    const double inv_t = has_pos_t ? (1.0 / static_cast<double>(temp)) : 1.0;

    // Parallel 16-lane legacy load OR 0-stack warp-parallel 48->16 Hybrid merge
    // OR 0-stack __shared__-backed general gather (0 bytes local stack frame!).
    int32_t n_valid = 0;
    bool has_dup_id = false;
    bool gather_done = false;
    double extra_tail_lse = neg_inf_d;

    if (asym_quota_ok) {
        float   mv  = neg_inf_f;
        int32_t mid = -1;
        if (lane < kNumCands) {
            int r = 0, k = 0;
            if (w == 4) {
                if (lane < 12)      { r = 0; k = lane; }
                else if (lane < 14) { r = 1; k = lane - 12; }
                else if (lane == 14){ r = 2; k = 0; }
                else                { r = 3; k = 0; }
            } else {
                r = 0;
                k = (lane < 12) ? lane : -1;
            }
            if (k >= 0) {
                const auto& rk = gathered_wxbc[static_cast<size_t>(r) * bc + bi];
                const float   rv = rk.v[k];
                const int32_t ri = rk.id[k];
                if (ri >= 0 && isfinite(rv)) {
                    mv  = rv;
                    mid = ri;
                }
            }
            detail_p17f::bitonic_sort_16_desc(mv, mid, lane);
            bool dup = false;
            if constexpr (Fast) {
                const unsigned peers = __match_any_sync(0xffffu, mid);
                dup = mid >= 0 && (peers & (peers-1u));
            } else {
                #pragma unroll
                for (int d = 1; d < 16; ++d) {
                    const int32_t oid = __shfl_sync(0xFFFFu, mid, (lane + d) & 15, 16);
                    if (mid >= 0 && oid == mid) dup = true;
                }
            }
            has_dup_id = (__any_sync(0xFFFFu, dup) != 0);
            n_valid = __popc(__ballot_sync(0xFFFFu, mid >= 0));
            sm_cands[lane].logit = mv;
            sm_cands[lane].id    = mid;
        }
        has_dup_id = (__shfl_sync(0xFFFFFFFFu, has_dup_id ? 1 : 0, 0) != 0);
        n_valid    = __shfl_sync(0xFFFFFFFFu, n_valid, 0);
        gather_done = !has_dup_id;
    } else if (shared_gumbel_on && cfg.hybrid_toprace && w == 4) {
        // 0-stack warp-parallel 48->16 Hybrid `Clean-12 U Race-4` merge!
        // Lanes 0..31 hold slot `idx0 = lane` (0..31); lanes 0..15 also hold `idx1 = lane + 32` (32..47).
        float   v0  = neg_inf_f, v1  = neg_inf_f;
        int32_t id0 = -1,        id1 = -1;
        {
            const int r0 = lane / kAsymMaxRankCands;
            const int k0 = lane - r0 * kAsymMaxRankCands;
            const auto& rk0 = gathered_wxbc[static_cast<size_t>(r0) * bc + bi];
            const float   rv0 = rk0.v[k0];
            const int32_t ri0 = rk0.id[k0];
            if (ri0 >= 0 && isfinite(rv0)) { v0 = rv0; id0 = ri0; }
            sm_pool_id[lane] = id0;
        }
        if (lane < 16) {
            const int idx1 = lane + 32;
            const int r1   = idx1 / kAsymMaxRankCands;
            const int k1   = idx1 - r1 * kAsymMaxRankCands;
            const auto& rk1 = gathered_wxbc[static_cast<size_t>(r1) * bc + bi];
            const float   rv1 = rk1.v[k1];
            const int32_t ri1 = rk1.id[k1];
            if (ri1 >= 0 && isfinite(rv1)) { v1 = rv1; id1 = ri1; }
            sm_pool_id[idx1] = id1;
        }
        __syncwarp();

        // Exact uniqueness check across all 48 slots (TP4 vocab shards are disjoint -> dup=false in production)
        bool dup = false;
        if (id0 >= 0) {
            for (int p = 0; p < lane; ++p) {
                if (sm_pool_id[p] == id0) { dup = true; break; }
            }
        }
        if (!dup && id1 >= 0) {
            const int idx1 = lane + 32;
            for (int p = 0; p < idx1; ++p) {
                if (sm_pool_id[p] == id1) { dup = true; break; }
            }
        }
        has_dup_id = (__any_sync(0xFFFFFFFFu, dup) != 0);
        const int32_t n_total = __popc(__ballot_sync(0xFFFFFFFFu, id0 >= 0))
                              + __popc(__ballot_sync(0xFFFFFFFFu, id1 >= 0));

        if (!has_dup_id && n_total > kTop16MaxCands) {
            // 1. 12 warp-parallel Clean argmax rounds -> `sm_cands[0..11]`
            #pragma unroll
            for (int k = 0; k < kHybridMergeCleanK; ++k) {
                float   bv  = v0;
                int32_t bid = id0;
                if (cand_better(v1, id1, bv, bid)) { bv = v1; bid = id1; }
                detail_p17f::warp_argmax_step<Fast>(bv, bid);
                if (lane == 0) {
                    sm_cands[k].logit = bv;
                    sm_cands[k].id    = bid;
                }
                if (bid >= 0) {
                    if (id0 == bid) { v0 = neg_inf_f; id0 = -1; }
                    if (id1 == bid) { v1 = neg_inf_f; id1 = -1; }
                }
            }

            // 2. Parallel Philox Gumbel race score for remaining untaken slots (<= 2 calls/lane!)
            float s0 = (id0 >= 0)
                ? hybrid_race_score_f32(v0, inv_t, seed, seq_pos, static_cast<uint32_t>(id0))
                : neg_inf_f;
            float s1 = (id1 >= 0)
                ? hybrid_race_score_f32(v1, inv_t, seed, seq_pos, static_cast<uint32_t>(id1))
                : neg_inf_f;

            // Subnormal temperature can overflow inv_tf to +inf -> 0 * +inf = NaN race scores.
            // Route nonfinite race scores through the 0-stack __shared__ serial gather below so
            // GPU matches CPU sequential `race_better` tie-breaking 0-ULP!
            const bool any_nonfinite_race = (__any_sync(
                0xFFFFFFFFu,
                ((id0 >= 0 && !gt8_isfinite_f32(s0)) || (id1 >= 0 && !gt8_isfinite_f32(s1))) ? 1 : 0) != 0);

            if (!any_nonfinite_race) {
                // 3. 4 warp-parallel Race argmax rounds -> `sm_cands[12..15]`
                #pragma unroll
                for (int k = kHybridMergeCleanK; k < kTop16MaxCands; ++k) {
                    float   bs  = s0;
                    float   bv  = v0;
                    int32_t bid = id0;
                    if (race_better(s1, id1, bs, bid)) { bs = s1; bv = v1; bid = id1; }
                    detail_p17f::warp_argmax_race_step<Fast>(bs, bv, bid);
                    if (lane == 0) {
                        sm_cands[k].logit = bv;
                        sm_cands[k].id    = bid;
                    }
                    if (bid >= 0) {
                        if (id0 == bid) { s0 = neg_inf_f; v0 = neg_inf_f; id0 = -1; }
                        if (id1 == bid) { s1 = neg_inf_f; v1 = neg_inf_f; id1 = -1; }
                    }
                }
                __syncwarp();

                // 4. Sort chosen 16 candidates descending by clean logit `v` (exact `v_max` & `gap12`!)
                if (lane < kNumCands) {
                    float   mv  = sm_cands[lane].logit;
                    int32_t mid = sm_cands[lane].id;
                    detail_p17f::bitonic_sort_16_desc(mv, mid, lane);
                    sm_cands[lane].logit = mv;
                    sm_cands[lane].id    = mid;
                }

                // 5. Exact two-pass FP64 `extra_tail_lse` over remaining untaken slots (0-ULP == CPU!)
                const double x0 = (id0 >= 0) ? (static_cast<double>(v0) * inv_t) : neg_inf_d;
                const double x1 = (id1 >= 0) ? (static_cast<double>(v1) * inv_t) : neg_inf_d;
                double emax = (x0 > x1) ? x0 : x1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const double ox = __shfl_xor_sync(0xFFFFFFFFu, emax, off);
                    if (ox > emax) emax = ox;
                }
                if (gt8_isfinite_f64(emax)) {
                    double e0 = 0.0;
                    if (id0 >= 0 && gt8_isfinite_f64(x0)) {
                        const double d0 = x0 - emax;
                        if (d0 > -745.0) e0 = ds41::bverify::bv_exp(d0);
                    }
                    sm_d.evict_exp[lane] = e0;
                    if (lane < 16) {
                        double e1 = 0.0;
                        if (id1 >= 0 && gt8_isfinite_f64(x1)) {
                            const double d1 = x1 - emax;
                            if (d1 > -745.0) e1 = ds41::bverify::bv_exp(d1);
                        }
                        sm_d.evict_exp[lane + 32] = e1;
                    }
                    __syncwarp();
                    if (lane == 0) {
                        double esum = 0.0;
                        #pragma unroll
                        for (int i = 0; i < kHybridMaxPoolSize; ++i) esum += sm_d.evict_exp[i];
                        if (esum > 0.0 && gt8_isfinite_f64(esum)) {
                            extra_tail_lse = emax + ds41::bverify::bv_log(esum);
                        }
                    }
                }
                n_valid = kTop16MaxCands;
                gather_done = true;
            }
        }
    }

    if (!gather_done) {
        // Order prior lane 0..15 writes to `sm_cands` before lane 0 rebuilds it.
        __syncwarp();
        // 0-stack general gather (handles duplicates, w in {2,3}, non-asym >16 clean/hybrid):
        // bit-identical to `gather_{hybrid_,}top16_lse_from_asym_ranks` using __shared__ only!
        if (lane == 0) {
            int32_t n = 0;
            if (cfg.hybrid_toprace && shared_gumbel_on) {
                int32_t m = 0;
                for (int32_t r = 0; r < w; ++r) {
                    const auto& rk = gathered_wxbc[static_cast<size_t>(r) * bc + bi];
                    for (int32_t k = 0; k < kAsymMaxRankCands; ++k) {
                        const float   v  = rk.v[k];
                        const int32_t id = rk.id[k];
                        if (id < 0 || !gt8_isfinite_f32(v)) continue;
                        bool dup = false;
                        for (int32_t i = 0; i < m; ++i) {
                            if (sm_work.fb.pool_id[i] == id) {
                                if (v > sm_work.fb.pool_logit[i]) sm_work.fb.pool_logit[i] = v;
                                dup = true;
                                break;
                            }
                        }
                        if (!dup && m < kHybridMaxPoolSize) {
                            sm_work.fb.pool_logit[m] = v;
                            sm_work.fb.pool_id[m]    = id;
                            sm_work.fb.taken[m]      = 0u;
                            ++m;
                        }
                    }
                }
                if (m <= kTop16MaxCands) {
                    for (int32_t i = 0; i < m; ++i) sm_cands[n++] = {sm_work.fb.pool_logit[i], sm_work.fb.pool_id[i]};
                } else {
                    for (int32_t c = 0; c < kHybridMergeCleanK; ++c) {
                        int32_t best_i = -1;
                        for (int32_t i = 0; i < m; ++i) {
                            if (sm_work.fb.taken[i] != 0u) continue;
                            if (best_i < 0 || cand_better(sm_work.fb.pool_logit[i], sm_work.fb.pool_id[i],
                                                          sm_work.fb.pool_logit[best_i], sm_work.fb.pool_id[best_i])) {
                                best_i = i;
                            }
                        }
                        if (best_i < 0) break;
                        sm_work.fb.taken[best_i] = 1u;
                        sm_cands[n++] = {sm_work.fb.pool_logit[best_i], sm_work.fb.pool_id[best_i]};
                    }
                    for (int32_t i = 0; i < m; ++i) {
                        sm_work.fb.race_s[i] = (sm_work.fb.taken[i] == 0u)
                            ? hybrid_race_score_f32(sm_work.fb.pool_logit[i], inv_t, seed, seq_pos,
                                                    static_cast<uint32_t>(sm_work.fb.pool_id[i]))
                            : neg_inf_f;
                    }
                    while (n < kTop16MaxCands) {
                        int32_t best_i = -1;
                        for (int32_t i = 0; i < m; ++i) {
                            if (sm_work.fb.taken[i] != 0u) continue;
                            if (best_i < 0 || race_better(sm_work.fb.race_s[i], sm_work.fb.pool_id[i],
                                                          sm_work.fb.race_s[best_i], sm_work.fb.pool_id[best_i])) {
                                best_i = i;
                            }
                        }
                        if (best_i < 0) break;
                        sm_work.fb.taken[best_i] = 1u;
                        sm_cands[n++] = {sm_work.fb.pool_logit[best_i], sm_work.fb.pool_id[best_i]};
                    }
                    double extra_max = neg_inf_d;
                    for (int32_t i = 0; i < m; ++i) {
                        if (sm_work.fb.taken[i] != 0u) continue;
                        const double x = static_cast<double>(sm_work.fb.pool_logit[i]) * inv_t;
                        if (gt8_isfinite_f64(x) && x > extra_max) extra_max = x;
                    }
                    if (gt8_isfinite_f64(extra_max)) {
                        double extra_sum = 0.0;
                        for (int32_t i = 0; i < m; ++i) {
                            if (sm_work.fb.taken[i] != 0u) continue;
                            const double x = static_cast<double>(sm_work.fb.pool_logit[i]) * inv_t;
                            if (gt8_isfinite_f64(x)) {
                                const double d = x - extra_max;
                                if (d > -745.0) extra_sum += ds41::bverify::bv_exp(d);
                            }
                        }
                        if (extra_sum > 0.0 && gt8_isfinite_f64(extra_sum)) {
                            extra_tail_lse = extra_max + ds41::bverify::bv_log(extra_sum);
                        }
                    }
                }
            } else {
                double extra_max = neg_inf_d;
                double extra_sum = 0.0;
                auto accum_extra_tail = [&](float v) {
                    const double x = static_cast<double>(v) * inv_t;
                    if (!gt8_isfinite_f64(x)) return;
                    if (extra_sum <= 0.0 || !gt8_isfinite_f64(extra_max)) {
                        extra_max = x;
                        extra_sum = 1.0;
                    } else if (x > extra_max) {
                        const double d = extra_max - x;
                        extra_sum = ((d > -745.0) ? (extra_sum * ds41::bverify::bv_exp(d)) : 0.0) + 1.0;
                        extra_max = x;
                    } else {
                        const double d = x - extra_max;
                        if (d > -745.0) extra_sum += ds41::bverify::bv_exp(d);
                    }
                };
                for (int32_t r = 0; r < w; ++r) {
                    const auto& rk = gathered_wxbc[static_cast<size_t>(r) * bc + bi];
                    for (int32_t k = 0; k < kAsymMaxRankCands; ++k) {
                        const float   v  = rk.v[k];
                        const int32_t id = rk.id[k];
                        if (id < 0 || !gt8_isfinite_f32(v)) continue;
                        bool dup = false;
                        for (int32_t i = 0; i < n; ++i) {
                            if (sm_cands[i].id == id) {
                                if (v > sm_cands[i].logit) sm_cands[i].logit = v;
                                dup = true;
                                break;
                            }
                        }
                        if (dup) continue;
                        if (n < kTop16MaxCands) {
                            sm_cands[n++] = {v, id};
                        } else {
                            int32_t worst = 0;
                            for (int32_t i = 1; i < n; ++i) {
                                if (cand_better(sm_cands[worst].logit, sm_cands[worst].id,
                                                sm_cands[i].logit, sm_cands[i].id)) {
                                    worst = i;
                                }
                            }
                            if (cand_better(v, id, sm_cands[worst].logit, sm_cands[worst].id)) {
                                accum_extra_tail(sm_cands[worst].logit);
                                sm_cands[worst] = {v, id};
                            } else {
                                accum_extra_tail(v);
                            }
                        }
                    }
                }
                if (extra_sum > 0.0 && gt8_isfinite_f64(extra_max)) {
                    extra_tail_lse = extra_max + ds41::bverify::bv_log(extra_sum);
                }
            }
            for (int32_t i = 1; i < n; ++i) {
                const Top8Cand key = sm_cands[i];
                int32_t pos = i - 1;
                while (pos >= 0 && cand_better(key.logit, key.id, sm_cands[pos].logit, sm_cands[pos].id)) {
                    sm_cands[pos + 1] = sm_cands[pos];
                    --pos;
                }
                sm_cands[pos + 1] = key;
            }
            sm_n_valid = n;
        }
        __syncwarp();
        n_valid = sm_n_valid;
    }

    if (n_valid <= 0) {
        if (lane == 0) {
            DsparkTop8Out o{};
            o.primary_id   = -1;
            o.fork_alt_id  = -1;
            o.conf         = conf_j;
            o.p_top1       = 0.0f;
            o.p_top2       = 0.0f;
            o.gap_12       = 0.0f;
            o.switched     = 0u;
            o.n_cands      = 0u;
            o.pad          = 0u;
            o.set_gumbel_posterior(false);
            o.set_bayes_top16(false);
            o.set_alt_score_gap_f32(0.0f);
            o.fork2_alt_id = -1;
            o.p_top3       = 0.0f;
            o.pad2         = 0u;
            out_all[pack_offset + bi] = o;
            if (out_prev_toks != nullptr) {
                out_prev_toks[bi] = -1;
            }
            publish_top8_step(o, j, bc, bi, continuation_row, stream_mb, queued);
        }
        return;
    }

    // Parallel `tail_lse` across lanes 0..w (including optional slot `w` = `extra_tail_lse` -> 0-ULP == CPU!)
    if (lane < w) {
        const auto& rk = gathered_wxbc[static_cast<size_t>(lane) * bc + bi];
        double rl = neg_inf_d;
        if (gt8_isfinite_f32(rk.res_lse)) {
            rl = static_cast<double>(rk.res_lse);
            const double src_inv_t = (gt8_isfinite_f32(rk.inv_t_used) && rk.inv_t_used > 0.0f)
                ? static_cast<double>(rk.inv_t_used) : 1.0;
            if (gt8_isfinite_f64(inv_t) && inv_t > 0.0 && (src_inv_t != inv_t) && gt8_isfinite_f32(rk.res_max)) {
                const double rm = static_cast<double>(rk.res_max);
                rl = (rl - rm) + rm * (inv_t / src_inv_t);
            }
        }
        sm_rlse[lane] = rl;
    }
    if (lane == 0) {
        sm_rlse[w] = extra_tail_lse;
    }
    __syncwarp();

    double max_r_lse = neg_inf_d;
    #pragma unroll
    for (int r = 0; r <= 4; ++r) {
        if (r <= w && gt8_isfinite_f64(sm_rlse[r]) && sm_rlse[r] > max_r_lse) {
            max_r_lse = sm_rlse[r];
        }
    }
    if (lane <= w) {
        double ev = 0.0;
        if (gt8_isfinite_f64(max_r_lse) && gt8_isfinite_f64(sm_rlse[lane])) {
            const double d = sm_rlse[lane] - max_r_lse;
            if (d > -745.0) ev = ds41::bverify::bv_exp(d);
        }
        sm_rexp[lane] = ev;
    }
    __syncwarp();

    if (lane == 0) {
        double tail_lse = neg_inf_d;
        if (gt8_isfinite_f64(max_r_lse)) {
            double sum_e = 0.0;
            for (int r = 0; r <= w; ++r) sum_e += sm_rexp[r];
            if (sum_e > 0.0 && gt8_isfinite_f64(sum_e)) {
                tail_lse = max_r_lse + ds41::bverify::bv_log(sum_e);
            }
        }
        sm_tail_lse = tail_lse;
    }
    __syncwarp();

    const bool need_gumbel = shared_gumbel_on && (n_valid > 1);
    const bool need_bayes_or_b2 = need_gumbel && (use_b2 || use_bayes);

    // Parallel `full_lse` FP64 `bv_exp` across lanes 0..16 + parallel Philox4x32-10 across lanes 0..15!
    const double tail_lse = sm_tail_lse;
    double m_s = static_cast<double>(sm_cands[0].logit) * inv_t;
    if (gt8_isfinite_f64(tail_lse) && tail_lse > m_s) m_s = tail_lse;

    if (lane < kNumCands) {
        if (lane < n_valid) {
            const double scaled = static_cast<double>(sm_cands[lane].logit) * inv_t;
            const double dx = scaled - m_s;
            sm_wi[lane] = (dx > -745.0) ? ds41::bverify::bv_exp(dx) : 0.0;
            if (need_gumbel) {
                const double gv = philox_ds41_gumbel_f64(
                    seed, seq_pos, static_cast<uint32_t>(sm_cands[lane].id));
                sm_g64[lane]    = gv;
                sm_vals_b[lane] = static_cast<float>(scaled);
                sm_g_b[lane]    = static_cast<float>(gv);
            }
        } else {
            sm_wi[lane] = 0.0;
            if (need_gumbel) {
                sm_g64[lane]    = 0.0;
                sm_vals_b[lane] = static_cast<float>(static_cast<double>(sm_cands[n_valid - 1].logit) * inv_t) - 20.0f;
                sm_g_b[lane]    = 0.0f;
            }
        }
    } else if (lane == kNumCands) {
        double w_tail = 0.0;
        if (gt8_isfinite_f64(tail_lse)) {
            const double dt = tail_lse - m_s;
            if (dt > -745.0) w_tail = ds41::bverify::bv_exp(dt);
        }
        sm_wi[kNumCands] = w_tail;
    }
    __syncwarp();

    if (!need_gumbel) {
        if (lane == 0) {
            double sum_c = 0.0;
            for (int32_t i = 0; i < n_valid; ++i) sum_c += sm_wi[i];
            const double z_full = sum_c + sm_wi[kNumCands];
            const double inv_z = (z_full > 0.0 && gt8_isfinite_f64(z_full)) ? (1.0 / z_full) : 0.0;

            DsparkTop8Out o{};
            o.primary_id   = sm_cands[0].id;
            o.fork_alt_id  = (n_valid >= 2) ? sm_cands[1].id : -1;
            o.conf         = conf_j;
            o.p_top1       = static_cast<float>(ds41::bverify::bv_clamp01(sm_wi[0] * inv_z));
            o.p_top2       = (n_valid >= 2) ? static_cast<float>(ds41::bverify::bv_clamp01(sm_wi[1] * inv_z)) : 0.0f;
            o.gap_12       = (n_valid >= 2) ? (sm_cands[0].logit - sm_cands[1].logit) : 1e6f;
            o.switched     = 0u;
            o.n_cands      = static_cast<uint8_t>(n_valid);
            o.pad          = 0u;
            o.set_gumbel_posterior(false);
            o.set_bayes_top16(false);
            o.set_alt_score_gap_f32((n_valid >= 2) ? o.gap_12 : 1e6f);
            o.fork2_alt_id = (n_valid >= 3) ? sm_cands[2].id : -1;
            o.p_top3       = (n_valid >= 3) ? static_cast<float>(ds41::bverify::bv_clamp01(sm_wi[2] * inv_z)) : 0.0f;
            o.pad2         = 0u;

            out_all[pack_offset + bi] = o;
            if (out_prev_toks != nullptr) {
                out_prev_toks[bi] = o.primary_id;
            }
            publish_top8_step(o, j, bc, bi, continuation_row, stream_mb, queued);
        }
        return;
    }

    if (!need_bayes_or_b2) {
        // 0-stack analytical Top-16 / Conditional-Top-2 scorer (`DS41_BAYES_TOP16=0` or `conditional_top2`):
        // 0-ULP bit-identical to `pick_top16_lse_from_cands` analytical path, using __shared__ only!
        if (lane == 0) {
            const float v1 = sm_cands[0].logit;
            for (int32_t i = 0; i < n_valid; ++i) {
                sm_d.anal.s_real[i] = static_cast<double>(sm_cands[i].logit) * inv_t + sm_g64[i];
            }
            const Top8SwitchParams sw = cfg.select_for_top_p(top_p);
            double best_margin = 0.0;
            int32_t best_idx = 0;
            const int32_t switch_limit = cfg.conditional_top2 ? 2 : n_valid;
            for (int32_t i = 1; i < switch_limit; ++i) {
                const double d = static_cast<double>(v1) - static_cast<double>(sm_cands[i].logit);
                if (d < sw.dmax) {
                    const double gdiff  = sm_g64[i] - sm_g64[0];
                    const double thresh = (sw.a * d + sw.b) * inv_t;
                    const double margin = gdiff - thresh;
                    if (margin > best_margin ||
                        (margin == best_margin && margin > 0.0 && sm_cands[i].id < sm_cands[best_idx].id)) {
                        best_margin = margin;
                        best_idx    = i;
                    }
                }
            }
            int32_t best_alt_idx  = -1;
            int32_t best_alt2_idx = -1;
            double  best_alt_sc   = neg_inf_d;
            double  best_alt2_sc  = neg_inf_d;
            for (int32_t i = 0; i < n_valid; ++i) {
                if (i == best_idx) continue;
                const double sc = sm_d.anal.s_real[i];
                if (best_alt_idx < 0 || sc > best_alt_sc ||
                    (sc == best_alt_sc && sm_cands[i].id < sm_cands[best_alt_idx].id)) {
                    best_alt2_sc  = best_alt_sc;
                    best_alt2_idx = best_alt_idx;
                    best_alt_sc   = sc;
                    best_alt_idx  = i;
                } else if (best_alt2_idx < 0 || sc > best_alt2_sc ||
                           (sc == best_alt2_sc && sm_cands[i].id < sm_cands[best_alt2_idx].id)) {
                    best_alt2_sc  = sc;
                    best_alt2_idx = i;
                }
            }
            const double sigma = (gt8_isfinite_f64(cfg.posterior_sigma) && cfg.posterior_sigma > 0.05)
                ? cfg.posterior_sigma : 0.85;
            double tau = sigma * inv_t;
            if (tau < 0.35) tau = 0.35;
            if (tau > 4.0)  tau = 4.0;
            const double inv_tau = 1.0 / tau;

            double s_max = sm_d.anal.s_real[0];
            for (int32_t i = 1; i < n_valid; ++i) {
                if (sm_d.anal.s_real[i] > s_max) s_max = sm_d.anal.s_real[i];
            }
            double sum_w = 0.0;
            for (int32_t i = 0; i < n_valid; ++i) {
                const double dx = (sm_d.anal.s_real[i] - s_max) * inv_tau;
                const double wi = (dx > -745.0) ? ds41::bverify::bv_exp(dx) : 0.0;
                sm_d.anal.w[i] = wi;
                sum_w += wi;
            }
            const double inv_sum_w = (sum_w > 0.0 && gt8_isfinite_f64(sum_w)) ? (1.0 / sum_w) : 0.0;
            auto pi_for = [&](int32_t idx) noexcept -> float {
                if (idx < 0 || idx >= n_valid) return 0.0f;
                double p_beat_tail = 1.0;
                if (gt8_isfinite_f64(tail_lse)) {
                    const double diff_t = tail_lse - sm_d.anal.s_real[idx];
                    if (diff_t > 50.0) {
                        p_beat_tail = 0.0;
                    } else if (diff_t > -745.0) {
                        const double lam = ds41::bverify::bv_exp(diff_t);
                        p_beat_tail = (lam > 745.0) ? 0.0 : ds41::bverify::bv_exp(-lam);
                    }
                }
                return static_cast<float>(ds41::bverify::bv_clamp01((sm_d.anal.w[idx] * inv_sum_w) * p_beat_tail));
            };

            DsparkTop8Out o{};
            o.primary_id   = sm_cands[best_idx].id;
            o.fork_alt_id  = (best_alt_idx >= 0) ? sm_cands[best_alt_idx].id : -1;
            o.conf         = conf_j;
            o.p_top1       = pi_for(best_idx);
            o.p_top2       = pi_for(best_alt_idx);
            o.gap_12       = v1 - sm_cands[1].logit;
            o.switched     = (best_idx != 0) ? 1u : 0u;
            o.n_cands      = static_cast<uint8_t>(n_valid);
            o.pad          = 0u;
            o.set_gumbel_posterior(true);
            o.set_bayes_top16(false);
            o.set_alt_score_gap_f32((best_alt_idx >= 0)
                ? static_cast<float>(sm_d.anal.s_real[best_idx] - best_alt_sc) : 1e6f);
            o.fork2_alt_id = (best_alt2_idx >= 0) ? sm_cands[best_alt2_idx].id : -1;
            o.p_top3       = pi_for(best_alt2_idx);
            o.pad2         = 0u;

            out_all[pack_offset + bi] = o;
            if (out_prev_toks != nullptr) {
                out_prev_toks[bi] = o.primary_id;
            }
            publish_top8_step(o, j, bc, bi, continuation_row, stream_mb, queued);
        }
        return;
    }

    if (lane == 0) {
        double sum_c = 0.0;
        for (int32_t i = 0; i < n_valid; ++i) sum_c += sm_wi[i];
        const double z_full = sum_c + sm_wi[kNumCands];
        sm_full_lse = (z_full > 0.0 && gt8_isfinite_f64(z_full)) ? (m_s + ds41::bverify::bv_log(z_full)) : m_s;
    }
    __syncwarp();

    // Parallel `sm_p[0..15] = expf(lp)` across lanes 0..15!
    const float full_lse_f = static_cast<float>(sm_full_lse);
    const bool full_lse_ok = gt8_isfinite_f32(full_lse_f);
    if (lane < kNumCands) {
        const float vb = sm_vals_b[lane];
        const float lp = (gt8_isfinite_f32(vb) && full_lse_ok)
            ? b16_clamp(vb - full_lse_f, -25.0f, 0.0f)
            : ((lane == 0) ? 0.0f : -25.0f);
        sm_p[lane] = expf(lp);
        sm_s[lane] = gt8_isfinite_f32(vb) ? (vb + sm_g_b[lane]) : (-1e30f + sm_g_b[lane]);
    }
    __syncwarp();

    const int32_t dj = (j < 0) ? 0 : ((j >= kMaxDepths) ? (kMaxDepths - 1) : j);
    if (lane == 0) {
        const float v_max = sm_vals_b[0];
        const bool v_max_ok = gt8_isfinite_f32(v_max);
        const float tail_f = static_cast<float>(tail_lse);
        const float res_lse_f = (gt8_isfinite_f64(tail_lse) && gt8_isfinite_f32(tail_f)) ? tail_f
                              : (v_max_ok ? (v_max - 30.0f) : -30.0f);
        sm_res_lse_f = res_lse_f;
        sm_gap12     = (v_max_ok && gt8_isfinite_f32(sm_vals_b[1]))
            ? b16_clamp(v_max - sm_vals_b[1], 0.0f, 15.0f) : 15.0f;
        sm_res_gap   = (v_max_ok && gt8_isfinite_f32(res_lse_f))
            ? b16_clamp(res_lse_f - v_max, -20.0f, 15.0f) : -20.0f;
        sm_depth_n   = static_cast<float>(dj) * 0.25f;

        float g_max = sm_g_b[0];
        float max_s = -1e30f;
        float second_s = -1e30f;
        int32_t max_s_idx = 0;
        float p_sum = 0.0f;
        float ent = 0.0f;
        #pragma unroll
        for (int32_t i = 0; i < kNumCands; ++i) {
            // The B2 residual only uses entropy, probabilities and rank.
            if (!Fast || !use_b2) {
                const float gi = sm_g_b[i];
                if (gi > g_max) g_max = gi;
                const float si = sm_s[i];
                if (si > max_s) {
                    second_s = max_s;
                    max_s = si;
                    max_s_idx = i;
                } else if (si > second_s) {
                    second_s = si;
                }
            }
            const float vb_i = sm_vals_b[i];
            const float lp = (gt8_isfinite_f32(vb_i) && full_lse_ok)
                ? b16_clamp(vb_i - full_lse_f, -25.0f, 0.0f)
                : ((i == 0) ? 0.0f : -25.0f);
            const float pi_clean = sm_p[i];
            p_sum += pi_clean;
            ent -= pi_clean * lp;
        }
        const float p_tail = b16_clamp(1.0f - b16_clamp(p_sum, 0.0f, 1.0f), 1e-7f, 1.0f);
        ent -= p_tail * logf(p_tail);
        sm_ent_n     = b16_clamp(ent * 0.20f, 0.0f, 3.0f);
        sm_conf_eff  = (conf_j >= 0.0f) ? conf_j : sm_p[0];
        sm_g_max     = g_max;
        sm_max_s     = max_s;
        sm_second_s  = second_s;
        sm_max_s_idx = max_s_idx;
    }
    __syncwarp();

    // Pass 33B. Reuse sorted IDs, full-mass probabilities, entropy and Philox.
    // The disabled specialization compiles out every B2 weight/context access.
    if (use_b2) {
        // The frozen Bayes scratch is idle in this specialization.
        static_assert(ds41::b2::E == 6 && ds41::b2::M == kNumCands);
        if (lane < ds41::b2::E + ds41::b2::M) {
            const float* ctx = b2_ctx + (bi * b2_stride + j) * ds41::b2::C;
            const float term = ds41::b2::context_term(b2_weights, ctx, lane);
            if (lane < ds41::b2::E) sm_p_max[lane] = term;
            else sm_w_att[lane - ds41::b2::E] = term;
        }
        __syncwarp();
        if (lane < kNumCands) {
            const float delta = ds41::b2::residual(b2_weights, sm_p_max, sm_w_att, sm_cands[lane].id,
                lane, sm_vals_b[lane], sm_vals_b[0], sm_vals_b[1], sm_p[lane], sm_ent_n, j);
            sm_logits[lane] = lane < n_valid ? (sm_vals_b[lane] + delta) + sm_g_b[lane] : neg_inf_f;
        } else if (lane == kNumCands) {
            sm_logits[lane] = sm_res_lse_f;
        }
    } else {
        // Parallel FC1 across lanes 0..15 with fully unrolled registers (0 bytes stack!)
        float h1_i[kH1];
        float dv_i = 0.0f;
        float dg0_i = 0.0f;
        if (lane < kNumCands) {
            const float v_max = sm_vals_b[0];
            const float g0    = sm_g_b[0];
            dv_i = (gt8_isfinite_f32(sm_vals_b[lane]) && gt8_isfinite_f32(v_max))
                ? b16_clamp(sm_vals_b[lane] - v_max, -20.0f, 0.0f)
                : ((lane == 0) ? 0.0f : -20.0f);
            dg0_i = b16_clamp(sm_g_b[lane] - g0, -15.0f, 15.0f);
            const float dgmax = b16_clamp(sm_g_b[lane] - sm_g_max, -15.0f, 0.0f);
            const float ds    = b16_clamp(sm_s[lane] - sm_max_s, -20.0f, 0.0f);
            const float rival = (lane == sm_max_s_idx) ? sm_second_s : sm_max_s;
            const float margin_rival = b16_clamp(sm_s[lane] - rival, -15.0f, 15.0f);
            const float tail_margin  = b16_clamp(sm_s[lane] - sm_res_lse_f, -15.0f, 20.0f);

            sm_w_att[lane] = expf(ds);

            const float x0  = dv_i * 0.25f;
            const float x1  = dg0_i * 0.25f;
            const float x2  = dgmax * 0.25f;
            const float x3  = ds * 0.25f;
            const float x4  = margin_rival * 0.25f;
            const float x5  = tail_margin * 0.20f;
            const float x6  = sm_p[lane];
            const float x7  = (lane == 0) ? 1.0f : 0.0f;
            const float x8  = sm_res_gap * 0.20f;
            const float x9  = sm_gap12 * 0.25f;
            const float x10 = sm_depth_n;
            const float x11 = sm_conf_eff;

            const float* fc1_w = b16_fc1_w();
            const float* fc1_b = b16_fc1_b();
            #pragma unroll
            for (int32_t o = 0; o < kH1; ++o) {
                const float* row = fc1_w + o * kFeatIn;
                float acc = fc1_b[o];
                acc += row[0] * x0;  acc += row[1] * x1;  acc += row[2] * x2;  acc += row[3] * x3;
                acc += row[4] * x4;  acc += row[5] * x5;  acc += row[6] * x6;  acc += row[7] * x7;
                acc += row[8] * x8;  acc += row[9] * x9;  acc += row[10] * x10; acc += row[11] * x11;
                const float v = b16_silu(acc);
                h1_i[o] = v;
                if (o < 12) sm_work.h1_pool[lane][o] = v;
            }
        }
        __syncwarp();

        // Parallel pooling across lanes 0..5 (p_max) + lane 6 (w_att_sum), preserving EXACT i=0..15 order!
        if (lane < 6) {
            float pm = -1e30f;
            #pragma unroll
            for (int32_t i = 0; i < kNumCands; ++i) {
                const float v = sm_work.h1_pool[i][lane];
                if (v > pm) pm = v;
            }
            sm_p_max[lane] = pm;
        } else if (lane == 6) {
            float w_att_sum = 0.0f;
            #pragma unroll
            for (int32_t i = 0; i < kNumCands; ++i) w_att_sum += sm_w_att[i];
            sm_inv_w = (w_att_sum > 0.0f) ? (1.0f / w_att_sum) : 0.0f;
        }
        __syncwarp();

        if (lane < 6) {
            const float inv_w = sm_inv_w;
            float pmean = 0.0f;
            #pragma unroll
            for (int32_t i = 0; i < kNumCands; ++i) {
                pmean += (sm_w_att[i] * inv_w) * sm_work.h1_pool[i][6 + lane];
            }
            sm_p_mean[lane] = pmean;
        }
        __syncwarp();

        // Parallel FC2+FC3 across lanes 0..15 + OTHER head on lane 16 (fully unrolled, 0 stack!)
        if (lane < kNumCands) {
            const float a_skip = b16_skip_dv()[dj];
            const float b_skip = b16_skip_g()[dj];
            const float* fc2_w = b16_fc2_w();
            const float* fc2_b = b16_fc2_b();
            const float* fc3_w = b16_fc3_w();
            const float pm0 = sm_p_max[0], pm1 = sm_p_max[1], pm2 = sm_p_max[2],
                        pm3 = sm_p_max[3], pm4 = sm_p_max[4], pm5 = sm_p_max[5];
            const float pn0 = sm_p_mean[0], pn1 = sm_p_mean[1], pn2 = sm_p_mean[2],
                        pn3 = sm_p_mean[3], pn4 = sm_p_mean[4], pn5 = sm_p_mean[5];
            float u = kFc3B + a_skip * dv_i + b_skip * dg0_i;
            #pragma unroll
            for (int32_t o = 0; o < kH2; ++o) {
                float acc = fc2_b[o];
                const float* row = fc2_w + o * (kH1 + 12);
                #pragma unroll
                for (int32_t c = 0; c < kH1; ++c) acc += row[c] * h1_i[c];
                acc += row[kH1 + 0] * pm0; acc += row[kH1 + 1] * pm1; acc += row[kH1 + 2] * pm2;
                acc += row[kH1 + 3] * pm3; acc += row[kH1 + 4] * pm4; acc += row[kH1 + 5] * pm5;
                acc += row[kH1 + 6] * pn0; acc += row[kH1 + 7] * pn1; acc += row[kH1 + 8] * pn2;
                acc += row[kH1 + 9] * pn3; acc += row[kH1 + 10] * pn4; acc += row[kH1 + 11] * pn5;
                u += fc3_w[o] * b16_silu(acc);
            }
            sm_logits[lane] = u;
        } else if (lane == kNumCands) {
            const float g0 = b16_clamp(sm_res_lse_f - sm_max_s, -20.0f, 15.0f) * 0.20f;
            const float g1 = sm_res_gap * 0.20f;
            const float g2 = sm_gap12 * 0.25f;
            const float g3 = sm_ent_n;
            const float g4 = sm_depth_n;
            const float g5 = sm_conf_eff;
            const float* oth1_w = b16_oth1_w();
            const float* oth1_b = b16_oth1_b();
            const float* oth2_w = b16_oth2_w();
            float u_oth = kOth2B;
            #pragma unroll
            for (int32_t o = 0; o < kHOth; ++o) {
                float acc = oth1_b[o];
                const float* row = oth1_w + o * (12 + kGlobIn);
                #pragma unroll
                for (int32_t c = 0; c < 6; ++c) acc += row[c] * sm_p_max[c];
                #pragma unroll
                for (int32_t c = 0; c < 6; ++c) acc += row[6 + c] * sm_p_mean[c];
                acc += row[12] * g0; acc += row[13] * g1; acc += row[14] * g2;
                acc += row[15] * g3; acc += row[16] * g4; acc += row[17] * g5;
                u_oth += oth2_w[o] * b16_silu(acc);
            }
            sm_logits[kNumCands] = u_oth;
        }
    } // frozen Bayes scorer
    __syncwarp();

    // Parallel 17-way `expf(sm_logits[lane] - max_l)` across lanes 0..16!
    float max_l = sm_logits[0];
    #pragma unroll
    for (int32_t i = 1; i < kNumClasses; ++i) {
        if (sm_logits[i] > max_l) max_l = sm_logits[i];
    }
    if (lane < kNumClasses) {
        sm_pi[lane] = expf(sm_logits[lane] - max_l);
    }
    __syncwarp();

    if (lane == 0) {
        float z = 0.0f;
        #pragma unroll
        for (int32_t i = 0; i < kNumClasses; ++i) z += sm_pi[i];
        const float inv_z = 1.0f / z;

        int32_t b1 = -1, b2 = -1, b3 = -1;
        float p1 = -1.0f, p2 = -1.0f, p3 = -1.0f;
        for (int32_t i = 0; i < n_valid; ++i) {
            const float pi_i = sm_pi[i] * inv_z;
            if (pi_i > p1) {
                p3 = p2; b3 = b2;
                p2 = p1; b2 = b1;
                p1 = pi_i; b1 = i;
            } else if (pi_i > p2) {
                p3 = p2; b3 = b2;
                p2 = pi_i; b2 = i;
            } else if (pi_i > p3) {
                p3 = pi_i; b3 = i;
            }
        }
        if (b1 < 0) b1 = 0;

        const double s_real_b1 = static_cast<double>(sm_cands[b1].logit) * inv_t + sm_g64[b1];
        const double s_real_b2 = (b2 >= 0)
            ? (static_cast<double>(sm_cands[b2].logit) * inv_t + sm_g64[b2])
            : -1e6;

        DsparkTop8Out o{};
        o.primary_id   = sm_cands[b1].id;
        o.fork_alt_id  = (b2 >= 0) ? sm_cands[b2].id : -1;
        o.conf         = conf_j;
        o.p_top1       = sm_pi[b1] * inv_z;
        o.p_top2       = (b2 >= 0) ? (sm_pi[b2] * inv_z) : 0.0f;
        o.gap_12       = sm_cands[0].logit - sm_cands[1].logit;
        o.switched     = (b1 != 0) ? 1u : 0u;
        o.n_cands      = static_cast<uint8_t>(n_valid);
        o.pad          = 0u;
        o.set_gumbel_posterior(true);
        o.set_bayes_top16(!use_b2);
        o.set_alt_score_gap_f32((b2 >= 0) ? (use_b2 ? sm_logits[b1] - sm_logits[b2]
                                                      : static_cast<float>(s_real_b1 - s_real_b2)) : 1e6f);
        o.fork2_alt_id = (b3 >= 0) ? sm_cands[b3].id : -1;
        o.p_top3       = (b3 >= 0) ? (sm_pi[b3] * inv_z) : 0.0f;
        o.pad2         = 0u;

        out_all[pack_offset + bi] = o;
        if (out_prev_toks != nullptr) {
            out_prev_toks[bi] = o.primary_id;
        }
        // Fused C1 mailbox publish (eliminates 5 separate launches/step when bc == 1!)
        publish_top8_step(o, j, bc, bi, continuation_row, stream_mb, queued);
    }
}

template <int K_LOCAL, int K_CLEAN_HYB = K_LOCAL, int K_RACE_HYB = 0>
inline void launch_dspark_markov_asym_p17f_part_k(
    const float* d_base_logits,
    const int32_t* d_prev_toks,
    const __nv_bfloat16* d_mk_embed, int mk_embed_rows,
    const __nv_bfloat16* d_mk_head,  int mk_head_rows,
    const float* d_temps,
    ds41::gumbel_top8::RankTop12LseCand* d_part_top12,
    int bc, int K, int j, int V_local, int vocab_off, int D_mk, int n_ctas,
    cudaStream_t stream,
    float* d_draft_logits_out,
    float base_scale,
    float mk_scale,
    int base_stride,
    int j_base,
    const float* d_base_scale_vec,
    const __nv_bfloat16* d_res16_u = nullptr,
    const float* d_res16_h = nullptr,
    const float* d_res16_lam = nullptr,
    const int8_t* d_mk_head_i8 = nullptr,
    const float* d_mk_head_sc = nullptr,
    const float* d_mk_scale_vec = nullptr,
    const uint64_t* d_seeds = nullptr,
    const uint64_t* d_seq_pos_base = nullptr,
    int mk_keep_rows = kMkKeepAll
) {
    auto dispatch_i8 = [&](auto i8_tag, auto keep_tag) {
        constexpr bool I8 = decltype(i8_tag)::value;
        constexpr bool KEEP = decltype(keep_tag)::value;
        if (D_mk <= 256) {
            if (bc == 1) {
                dspark_markov_asym_p17f_part_kernel<1, 32, 32, 256, K_LOCAL, I8, K_CLEAN_HYB, K_RACE_HYB, kP37dRollout, KEEP><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                    d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                    d_part_top12, d_draft_logits_out,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base,
                    d_base_scale_vec, d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc,
                    d_mk_scale_vec, d_seeds, d_seq_pos_base, mk_keep_rows);
            } else if (bc == 2 && base_stride == 0) {
                dspark_markov_asym_p17f_part_kernel<2, 32, 32, 256, K_LOCAL, I8, K_CLEAN_HYB, K_RACE_HYB, kP37dRollout, KEEP><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                    d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                    d_part_top12, d_draft_logits_out,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base,
                    d_base_scale_vec, d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc,
                    d_mk_scale_vec, d_seeds, d_seq_pos_base, mk_keep_rows);
            } else if (bc <= 4) {
                dspark_markov_asym_p17f_part_kernel<4, 32, 32, 256, K_LOCAL, I8, K_CLEAN_HYB, K_RACE_HYB, kP37dRollout, KEEP><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                    d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                    d_part_top12, d_draft_logits_out,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base,
                    d_base_scale_vec, d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc,
                    d_mk_scale_vec, d_seeds, d_seq_pos_base, mk_keep_rows);
            } else if (bc <= 8) {
                dspark_markov_asym_p17f_part_kernel<8, 24, 32, 256, K_LOCAL, I8, K_CLEAN_HYB, K_RACE_HYB, kP37dRollout, KEEP><<<dim3(n_ctas, 1), 768, 0, stream>>>(
                    d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                    d_part_top12, d_draft_logits_out,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base,
                    d_base_scale_vec, d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc,
                    d_mk_scale_vec, d_seeds, d_seq_pos_base, mk_keep_rows);
            } else {
                const int y_tiles = (bc + 15) / 16;
                dspark_markov_asym_p17f_part_kernel<16, 16, 16, 256, K_LOCAL, I8, K_CLEAN_HYB, K_RACE_HYB, kP37dRollout, KEEP><<<dim3(n_ctas, y_tiles), 512, 0, stream>>>(
                    d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                    d_part_top12, d_draft_logits_out,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base,
                    d_base_scale_vec, d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc,
                    d_mk_scale_vec, d_seeds, d_seq_pos_base, mk_keep_rows);
            }
        } else {
            if (bc == 1) {
                dspark_markov_asym_p17f_part_kernel<1, 32, 32, 512, K_LOCAL, I8, K_CLEAN_HYB, K_RACE_HYB><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                    d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                    d_part_top12, d_draft_logits_out,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base,
                    d_base_scale_vec, d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc,
                    d_mk_scale_vec, d_seeds, d_seq_pos_base, mk_keep_rows);
            } else if (bc <= 4) {
                dspark_markov_asym_p17f_part_kernel<4, 24, 32, 512, K_LOCAL, I8, K_CLEAN_HYB, K_RACE_HYB><<<dim3(n_ctas, 1), 768, 0, stream>>>(
                    d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                    d_part_top12, d_draft_logits_out,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base,
                    d_base_scale_vec, d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc,
                    d_mk_scale_vec, d_seeds, d_seq_pos_base, mk_keep_rows);
            } else {
                const int y_tiles = (bc + 7) / 8;
                dspark_markov_asym_p17f_part_kernel<8, 16, 32, 512, K_LOCAL, I8, K_CLEAN_HYB, K_RACE_HYB><<<dim3(n_ctas, y_tiles), 512, 0, stream>>>(
                    d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                    d_part_top12, d_draft_logits_out,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base,
                    d_base_scale_vec, d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc,
                    d_mk_scale_vec, d_seeds, d_seq_pos_base, mk_keep_rows);
            }
        }
    };
    if (d_mk_head_i8 != nullptr && d_mk_head_sc != nullptr) {
        // One node only (12 candidates per rank there). All other launches use the kernel without the split.
        if constexpr (K_LOCAL == 12) {
            if (mk_keep_rows != kMkKeepAll && D_mk <= 256) {
                dispatch_i8(std::true_type{}, std::true_type{});
                return;
            }
        }
        dispatch_i8(std::true_type{}, std::false_type{});
    } else {
        dispatch_i8(std::false_type{}, std::false_type{});
    }
}

inline void launch_dspark_markov_asym_p17f_part(
    const float* d_base_logits,
    const int32_t* d_prev_toks,
    const __nv_bfloat16* d_mk_embed, int mk_embed_rows,
    const __nv_bfloat16* d_mk_head,  int mk_head_rows,
    const float* d_temps,
    ds41::gumbel_top8::RankTop12LseCand* d_part_top12,
    int bc, int K, int j, int V_local, int vocab_off, int D_mk, int n_ctas,
    int k_local,
    cudaStream_t stream,
    float* d_draft_logits_out = nullptr,
    float base_scale = 1.0f,
    float mk_scale = 1.0f,
    int base_stride = -1,
    int j_base = -1,
    const float* d_base_scale_vec = nullptr,
    const __nv_bfloat16* d_res16_u = nullptr,
    const float* d_res16_h = nullptr,
    const float* d_res16_lam = nullptr,
    const int8_t* d_mk_head_i8 = nullptr,
    const float* d_mk_head_sc = nullptr,
    const float* d_mk_scale_vec = nullptr,
    const uint64_t* d_seeds = nullptr,
    const uint64_t* d_seq_pos_base = nullptr,
    int k_race_local = 0,
    int mk_keep_rows = kMkKeepAll
) {
    const bool use_hyb = (k_race_local > 0 && d_seeds != nullptr && d_seq_pos_base != nullptr);
    if (use_hyb) {
        if (k_local >= 12) {
            launch_dspark_markov_asym_p17f_part_k<12, 8, 4>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                d_part_top12, bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream,
                d_draft_logits_out, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc, d_mk_scale_vec, d_seeds, d_seq_pos_base, mk_keep_rows);
        } else if (k_local == 4) {
            launch_dspark_markov_asym_p17f_part_k<4, 4, 4>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                d_part_top12, bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream,
                d_draft_logits_out, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc, d_mk_scale_vec, d_seeds, d_seq_pos_base, mk_keep_rows);
        } else if (k_local == 2) {
            launch_dspark_markov_asym_p17f_part_k<2, 4, 4>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                d_part_top12, bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream,
                d_draft_logits_out, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc, d_mk_scale_vec, d_seeds, d_seq_pos_base, mk_keep_rows);
        } else {
            launch_dspark_markov_asym_p17f_part_k<1, 4, 4>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                d_part_top12, bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream,
                d_draft_logits_out, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc, d_mk_scale_vec, d_seeds, d_seq_pos_base, mk_keep_rows);
        }
        return;
    }
    if (k_local >= 12) {
        launch_dspark_markov_asym_p17f_part_k<12>(
            d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
            d_part_top12, bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream,
            d_draft_logits_out, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
            d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc, d_mk_scale_vec, nullptr, nullptr, mk_keep_rows);
    } else if (k_local == 4) {
        launch_dspark_markov_asym_p17f_part_k<4>(
            d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
            d_part_top12, bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream,
            d_draft_logits_out, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
            d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc, d_mk_scale_vec, nullptr, nullptr, mk_keep_rows);
    } else if (k_local == 2) {
        launch_dspark_markov_asym_p17f_part_k<2>(
            d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
            d_part_top12, bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream,
            d_draft_logits_out, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
            d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc, d_mk_scale_vec, nullptr, nullptr, mk_keep_rows);
    } else {
        launch_dspark_markov_asym_p17f_part_k<1>(
            d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
            d_part_top12, bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream,
            d_draft_logits_out, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
            d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc, d_mk_scale_vec, nullptr, nullptr, mk_keep_rows);
    }
}

inline void launch_dspark_asym_lse_final_pack_p17f(
    const ds41::gumbel_top8::RankTop12LseCand* d_part_top12,
    ds41::gumbel_top8::RankTop12LseCand* d_out_top12,
    int bc, int n_ctas, int pack_offset, int k_local, cudaStream_t stream,
    const uint64_t* d_seeds = nullptr,
    const uint64_t* d_seq_pos_base = nullptr,
    const float* d_temps = nullptr,
    int j = 0,
    int k_race_local = 0,
    const RowMap* map = nullptr // up to three nodes, without the race
) {
    if (map != nullptr) {
        const auto launch = [&](auto k) {
            constexpr int KL = decltype(k)::value;
            dspark_asym_lse_final_pack_p17f_kernel<KL, KL, 0, kP37dRollout, RowMap><<<bc, 256, 0, stream>>>(
                d_part_top12, d_out_top12, bc, n_ctas, pack_offset, nullptr, nullptr, nullptr, 0, *map);
        };
        if (k_local >= 12) launch(std::integral_constant<int, 12>{});
        else if (k_local == 4) launch(std::integral_constant<int, 4>{});
        else launch(std::integral_constant<int, 2>{});
        return;
    }
    const bool use_hyb = (k_race_local > 0 && d_seeds != nullptr && d_seq_pos_base != nullptr && d_temps != nullptr);
    if (use_hyb) {
        if (k_local >= 12) {
            dspark_asym_lse_final_pack_p17f_kernel<12, 8, 4><<<bc, 256, 0, stream>>>(
                d_part_top12, d_out_top12, bc, n_ctas, pack_offset, d_seeds, d_seq_pos_base, d_temps, j);
        } else if (k_local == 4) {
            dspark_asym_lse_final_pack_p17f_kernel<4, 4, 4><<<bc, 256, 0, stream>>>(
                d_part_top12, d_out_top12, bc, n_ctas, pack_offset, d_seeds, d_seq_pos_base, d_temps, j);
        } else if (k_local == 2) {
            dspark_asym_lse_final_pack_p17f_kernel<2, 4, 4><<<bc, 256, 0, stream>>>(
                d_part_top12, d_out_top12, bc, n_ctas, pack_offset, d_seeds, d_seq_pos_base, d_temps, j);
        } else {
            dspark_asym_lse_final_pack_p17f_kernel<1, 4, 4><<<bc, 256, 0, stream>>>(
                d_part_top12, d_out_top12, bc, n_ctas, pack_offset, d_seeds, d_seq_pos_base, d_temps, j);
        }
        return;
    }
    if (k_local >= 12) {
        dspark_asym_lse_final_pack_p17f_kernel<12><<<bc, 256, 0, stream>>>(
            d_part_top12, d_out_top12, bc, n_ctas, pack_offset);
    } else if (k_local == 4) {
        dspark_asym_lse_final_pack_p17f_kernel<4><<<bc, 256, 0, stream>>>(
            d_part_top12, d_out_top12, bc, n_ctas, pack_offset);
    } else if (k_local == 2) {
        dspark_asym_lse_final_pack_p17f_kernel<2><<<bc, 256, 0, stream>>>(
            d_part_top12, d_out_top12, bc, n_ctas, pack_offset);
    } else {
        dspark_asym_lse_final_pack_p17f_kernel<1><<<bc, 256, 0, stream>>>(
            d_part_top12, d_out_top12, bc, n_ctas, pack_offset);
    }
}

#endif // DS41_DSPARK_P17F_ENGINE_ONLY
#endif // __CUDACC__

} // namespace ds41::dspark_p17f
