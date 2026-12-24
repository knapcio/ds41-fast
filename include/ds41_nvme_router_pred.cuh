#pragma once

// ============================================================================
// include/ds41_nvme_router_pred.cuh — GPU half of the next-layer expert predictor
//
// See `ds41_nvme_router_pred.hpp` for what it is for. Two launches per layer:
//   1. The router projection of layer L+1 on the normalized FFN input of layer L: the existing BINV router kernel
//      with the untouched gate weights, into a buffer of its own.
//   2. `rt_nvme_predict_next_layer_cold_kernel` (1 CTA): top 6 of every row, value of every expert over the rows,
//      experts that layer L+1 has in RAM masked out, the best 1..6 into the lookahead line of the doorbell.
// With DS41_OFFLOAD_ROUTER_PRED_REACH=2 the same two launches follow for layer L+2. They add to that line.
//
// Every value that changes from step to step is read on the device, so both launches may sit in a CUDA graph.
// ============================================================================

#include "ds41_nvme_router_pred.hpp"
#include "ds41_tp2_doorbell_abi.hpp"

#ifdef __CUDACC__

#include "ds41_decode_fused.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ds41::router_pred {

static_assert(kMaxCandidates <= ds41::tp2::kTp2DoorbellLookaheadMaxK, "A guess has to fit the hint in the doorbell");

// 384 threads, 12 warps of 32 lanes that take one row each: adds the worth of the top 6 of every row to sm_value[384].
static __device__ __forceinline__ void vote_rows(
    const float* __restrict__ raw_scores, const void* __restrict__ gate_bias, uint32_t bias_dtype, int M,
    const ds41::cold_shield::Rows* __restrict__ cold_shield, uint32_t* sm_value
) {
    constexpr int kWarps = kNumRoutedExperts / 32;
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int shield_rows = cold_shield != nullptr ? cold_shield->rows : 0;
    const int shield_live = cold_shield != nullptr ? cold_shield->live : 0;
    for (int m = tid >> 5; m < M; m += kWarps) {
        if (ds41::cold_shield::is_cut(m, shield_rows, shield_live)) continue;
        const float* row = raw_scores + static_cast<size_t>(m) * kNumRoutedExperts;
        float score[kWarps];
        #pragma unroll
        for (int t = 0; t < kWarps; ++t) {
            const int e = t * 32 + lane;
            score[t] = row[e] + ds41::decode_fused::detail::load_dense_elem(gate_bias, bias_dtype, e);
        }
        uint32_t used = 0u;
        for (int k = 0; k < kTopK; ++k) {
            float   best = -1e30f;
            int32_t id   = 1 << 29;
            #pragma unroll
            for (int t = 0; t < kWarps; ++t) {
                if ((used & (1u << t)) == 0u && ranks_before(score[t], t * 32 + lane, best, id)) {
                    best = score[t];
                    id   = t * 32 + lane;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   other    = __shfl_xor_sync(0xFFFFFFFFu, best, off);
                const int32_t other_id = __shfl_xor_sync(0xFFFFFFFFu, id, off);
                if (ranks_before(other, other_id, best, id)) {
                    best = other;
                    id   = other_id;
                }
            }
            if (id < kNumRoutedExperts && (id & 31) == lane) {
                used |= 1u << (id >> 5);
                atomicAdd(&sm_value[id], place_value(k));
            }
        }
    }
}

// 384 threads: one per expert, or 12 warps of 32 lanes that take one row each.
static __global__ void rt_nvme_predict_next_layer_cold_kernel(
    const float* __restrict__ raw_scores,              // [M, 384] scores of layer L+1
    const void* __restrict__ gate_bias,                // [384] of layer L+1
    uint32_t bias_dtype,
    const uint8_t* const* __restrict__ hot_slot_ptrs,  // [384] of layer L+1, null = not in RAM
    const uint64_t* __restrict__ d_req_seq,            // [1] request that layer L has just posted
    ds41::tp2::Tp2DoorbellAbi* __restrict__ doorbell,
    uint32_t next_layer,
    int M,
    int max_candidates,
    const ds41::cold_shield::Rows* __restrict__ cold_shield, // [1] (nullable) rows that layer L has cut do not vote
    bool second                                       // `next_layer` is L+2: keep the hint for L+1 and fill it up
) {
    __shared__ uint32_t sm_value[kNumRoutedExperts];
    __shared__ uint32_t sm_best[kMaxCandidates];
    const int tid = static_cast<int>(threadIdx.x);
    sm_value[tid] = 0u;
    if (tid < static_cast<int>(kMaxCandidates)) sm_best[tid] = 0u;
    __syncthreads();

    vote_rows(raw_scores, gate_bias, bias_dtype, M, cold_shield, sm_value);
    __syncthreads();

    uint32_t key = pack_key(sm_value[tid], tid);
    if (key != 0u && ds41::tp2::abi_dev_ld_acquire_sys_ptr(hot_slot_ptrs + tid) != nullptr) key = 0u;
    for (int c = 0; c < static_cast<int>(kMaxCandidates) && c < max_candidates; ++c) {
        if (key != 0u) atomicMax(&sm_best[c], key);
        __syncthreads();
        if (sm_best[c] == key) key = 0u;
    }

    // Seqlock of one writer: odd while the fields change, even once they belong together.
    if (tid != 0 || sm_best[0] == 0u) return;
    if (ds41::tp2::abi_dev_ld_acquire_sys_u32(&doorbell->fault) != ds41::tp2::kTp2FaultNone) return;
    const uint64_t seq = ds41::tp2::abi_dev_ld_acquire_sys_u64(&doorbell->prefetch_seq);
    ds41::tp2::abi_dev_st_release_sys_u64(&doorbell->prefetch_seq, seq + 1ull);
    ds41::tp2::abi_dev_fence_acq_rel_sys();
    uint64_t bm[ds41::tp2::kTp2DoorbellBitmapWords] = {}; // of the layer `prefetch_layer`
    uint32_t count = 0u;
    if (second) {
        const bool same = doorbell->prefetch_after_seq == *d_req_seq && doorbell->prefetch_layer + 1u == next_layer;
        count = same ? doorbell->prefetch_count : 0u;
        for (uint32_t c = 0u; c < kMaxCandidates && sm_best[c] != 0u && count < static_cast<uint32_t>(max_candidates); ++c) {
            doorbell->prefetch_eids[count++] = key_eid(sm_best[c]) | ds41::tp2::kTp2DoorbellLookaheadLayer2;
        }
        if (!same) {
            for (uint32_t w = 0u; w < ds41::tp2::kTp2DoorbellBitmapWords; ++w) doorbell->prefetch_bm[w] = 0ull;
        }
        next_layer -= 1u;
    } else {
        for (uint32_t c = 0u; c < kMaxCandidates && sm_best[c] != 0u; ++c) {
            const uint32_t eid = key_eid(sm_best[c]);
            doorbell->prefetch_eids[c] = eid;
            bm[eid >> 6u] |= 1ull << (eid & 63u);
            ++count;
        }
        for (uint32_t w = 0u; w < ds41::tp2::kTp2DoorbellBitmapWords; ++w) doorbell->prefetch_bm[w] = bm[w];
    }
    doorbell->prefetch_layer     = next_layer;
    doorbell->prefetch_count     = count;
    doorbell->prefetch_after_seq = *d_req_seq;
    ds41::tp2::abi_dev_st_release_sys_u64(&doorbell->prefetch_seq, seq + 2ull);
}

// `next_*` are those of layer L+1. The caller has posted the request of layer L on a stream that `stream` follows,
// and keeps `d_x_norm` and `*d_req_seq` as they are until both launches are done. With `second`, `next_*` are those of
// layer L+2, and the launches for L+1 come before on the same stream.
inline cudaError_t launch_nvme_predict_next_layer_cold(
    const __nv_bfloat16* d_x_norm,          // [M, 5120] normalized FFN input of layer L
    const __nv_bfloat16* next_gate_weight,  // [384, 5120]
    const void* next_gate_bias, uint32_t next_bias_dtype,
    const uint8_t* const* next_hot_slot_ptrs,
    const uint64_t* d_req_seq,
    ds41::tp2::Tp2DoorbellAbi* doorbell,
    float* d_raw,                           // [kMaxRows, 384] scratch
    int next_layer, int M, int I_shared, uint32_t max_candidates, cudaStream_t stream,
    const ds41::cold_shield::Rows* d_cold_shield = nullptr,
    bool second = false
) {
    if (M < 1 || M > kMaxRows) return cudaErrorInvalidValue;
    // No PDL: a dependent start would tie the kernel to whatever this stream ran before it.
    const cudaError_t err = ds41::decode_fused::launch_binv_router_only_gemv_p17e(
        d_x_norm, next_gate_weight, d_raw, M, I_shared, kHiddenSize, stream, /*pdl_override=*/0);
    if (err != cudaSuccess) return err;
    rt_nvme_predict_next_layer_cold_kernel<<<1, kNumRoutedExperts, 0, stream>>>(
        d_raw, next_gate_bias, next_bias_dtype, next_hot_slot_ptrs, d_req_seq, doorbell,
        static_cast<uint32_t>(next_layer), M, static_cast<int>(max_candidates), d_cold_shield, second);
    return cudaPeekAtLastError();
}

// ---------------------------------------------------------------------------
// DS41_OFFLOAD_PREFILL_AHEAD: the same guess for a prefill sweep, from its quantized expert input
// ---------------------------------------------------------------------------

static __global__ void rt_prefill_guess_rows_kernel(
    const uint8_t* __restrict__ act_fp8,   // [rows, 5120]
    const uint8_t* __restrict__ act_scale, // [rows, 160]
    __nv_bfloat16* __restrict__ out,       // [rows, 5120]
    size_t n
) {
    constexpr size_t kPerThread = 16u;
    size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x);
    for (size_t k = 0u; k < kPerThread; ++k, i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        if (i < n) out[i] = __float2bfloat16(ds41::prim::fp8_e4m3_to_float(act_fp8[i]) * ds41::prim::ue8m0_to_float(act_scale[i >> 5]));
    }
}

static __global__ void rt_prefill_guess_votes_kernel(
    const float* __restrict__ raw_scores, const void* __restrict__ gate_bias, uint32_t bias_dtype, int M,
    uint32_t* __restrict__ out_value // [384], host memory
) {
    __shared__ uint32_t sm_value[kNumRoutedExperts];
    sm_value[threadIdx.x] = 0u;
    __syncthreads();
    vote_rows(raw_scores, gate_bias, bias_dtype, M, nullptr, sm_value);
    __syncthreads();
    out_value[threadIdx.x] = sm_value[threadIdx.x];
}

// What each expert of the next layer is worth to these rows, into `h_value` once `stream` gets there.
inline cudaError_t launch_prefill_guess(
    const uint8_t* d_act_fp8, const uint8_t* d_act_scale, int rows,
    const __nv_bfloat16* next_gate_weight, const void* next_gate_bias, uint32_t next_bias_dtype, int I_shared,
    __nv_bfloat16* d_x, // [rows, 5120] scratch
    float* d_raw,       // [rows, 384] scratch
    uint32_t* h_value, cudaStream_t stream
) {
    if (rows < 1) return cudaErrorInvalidValue;
    const size_t n = static_cast<size_t>(rows) * kHiddenSize;
    rt_prefill_guess_rows_kernel<<<static_cast<unsigned>((n + 4095u) / 4096u), 256, 0, stream>>>(d_act_fp8, d_act_scale, d_x, n);
    for (int r = 0; r < rows; r += kMaxRows) {
        const cudaError_t err = ds41::decode_fused::launch_binv_router_only_gemv_p17e(
            d_x + static_cast<size_t>(r) * kHiddenSize, next_gate_weight, d_raw + static_cast<size_t>(r) * kNumRoutedExperts,
            std::min(rows - r, kMaxRows), I_shared, kHiddenSize, stream, /*pdl_override=*/0);
        if (err != cudaSuccess) return err;
    }
    rt_prefill_guess_votes_kernel<<<1, kNumRoutedExperts, 0, stream>>>(d_raw, next_gate_bias, next_bias_dtype, rows, h_value);
    return cudaPeekAtLastError();
}

} // namespace ds41::router_pred

#endif // __CUDACC__
