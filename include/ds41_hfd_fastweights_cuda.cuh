#pragma once

// ============================================================================
// include/ds41_hfd_fastweights_cuda.cuh — Pass 15N: HFD-1214 Blackwell sm_121a
//   L2-Resident Sharded Hippocampal Fast-Weights & Dopaminergic Online KD
//
// Kernels & Device Helpers (Zero RoCE, 0-ULP CPU==GPU, W=1 == W=4 Bit-Exact):
//   1. `HfdDeviceBank` / `HfdSlotBankView`:
//        Per-slot BF16 `F_s[V_local, R]` (R=32 -> 2.07 MB/slot; R=16 -> 1.03 MB/slot)
//        + `b_s[V_local]` (64 KiB/slot) + self-cleaning SWR prompt priming scratch.
//   2. `reset_slot(slot_id, stream)`:
//        Single coalesced `uint4` zero kernel (< 4 us).
//   3. `launch_hfd_prime_from_prompt_tokens(...)`:
//        Sharp-Wave Ripple (SWR) prompt priming at end of prefill (0 B RoCE, < 10 us).
//   4. `hfd_project_key_warp<R>(...)`:
//        Zero-weight orthogonal sign-folded Walsh-Hadamard key projection (< 3 us).
//   5. Zero-sync GPU-direct `launch_hfd_update_from_block_verify_device(...)`:
//        Dopaminergic surprise-gated full-vocab online KD on `aux_stream_`
//        reading ALREADY-COMPUTED `d_logits_local_`, `d_draft_logits_local_`,
//        `logZ_p`, `logZ_q` (~0.020-0.025 ms on GB10, 0 B RoCE!).
//   7. `launch_hfd_add_logits_batched(...)` +
//      inline `__device__ hfd_recall_delta_row_inline<R>(...)` (callable directly
//      inside `dspark_markov_argmax_batched` Phase B!):
//        Coalesced L2-resident fast-weight recall (< 0.015 ms on GB10!).
// ============================================================================

#include "ds41_cuda_primitives.cuh"
#include "ds41_hfd_fastweights.hpp"
#include "ds41_block_verify.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace ds41::hfd {

// ============================================================================
// GB10 sm_121a L2 Cache-Hint & Vectorized BF16 Helpers
// ============================================================================

__device__ __forceinline__ uint64_t hfd_evict_last_pol() { return ds41::prim::evict_last_pol(); }
__device__ __forceinline__ uint64_t hfd_evict_first_pol() { return ds41::prim::evict_first_pol(); }
__device__ __forceinline__ uint4 hfd_ld_u4_hint(const uint4* ptr, uint64_t pol) { return ds41::prim::ld_u4_pol(ptr, pol); }

__device__ __forceinline__ uint16_t hfd_ld_u16_hint(const uint16_t* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint16_t v;
    asm volatile("ld.global.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=h"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float hfd_ld_f32_hint(const float* ptr, uint64_t pol) { return ds41::prim::ld_f32_pol(ptr, pol); }

__device__ __forceinline__ void hfd_unpack_u4_bf16_safe(
    uint4 raw,
    float& f0, float& f1, float& f2, float& f3,
    float& f4, float& f5, float& f6, float& f7
) {
    f0 = bf16_bits_to_f32_safe(static_cast<uint16_t>(raw.x & 0xFFFFu));
    f1 = bf16_bits_to_f32_safe(static_cast<uint16_t>(raw.x >> 16));
    f2 = bf16_bits_to_f32_safe(static_cast<uint16_t>(raw.y & 0xFFFFu));
    f3 = bf16_bits_to_f32_safe(static_cast<uint16_t>(raw.y >> 16));
    f4 = bf16_bits_to_f32_safe(static_cast<uint16_t>(raw.z & 0xFFFFu));
    f5 = bf16_bits_to_f32_safe(static_cast<uint16_t>(raw.z >> 16));
    f6 = bf16_bits_to_f32_safe(static_cast<uint16_t>(raw.w & 0xFFFFu));
    f7 = bf16_bits_to_f32_safe(static_cast<uint16_t>(raw.w >> 16));
}

__device__ __forceinline__ uint4 hfd_pack_u4_bf16_finite(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7
) {
    uint4 out;
    out.x = static_cast<uint32_t>(f32_to_bf16_bits_finite(f0)) |
            (static_cast<uint32_t>(f32_to_bf16_bits_finite(f1)) << 16);
    out.y = static_cast<uint32_t>(f32_to_bf16_bits_finite(f2)) |
            (static_cast<uint32_t>(f32_to_bf16_bits_finite(f3)) << 16);
    out.z = static_cast<uint32_t>(f32_to_bf16_bits_finite(f4)) |
            (static_cast<uint32_t>(f32_to_bf16_bits_finite(f5)) << 16);
    out.w = static_cast<uint32_t>(f32_to_bf16_bits_finite(f6)) |
            (static_cast<uint32_t>(f32_to_bf16_bits_finite(f7)) << 16);
    return out;
}

// ============================================================================
// Device Slot State View & RAII Bank
// ============================================================================

struct HfdSlotBankView {
    uint16_t* d_F             = nullptr; // [max_slots, V_local, rank] BF16 raw bits
    uint16_t* d_b             = nullptr; // [max_slots, V_local] BF16 raw bits
    int32_t*  d_prime_counts  = nullptr; // [V_local] self-cleaning SWR count scratch
    int32_t*  d_prime_touched = nullptr; // [V_local] compact touched local vocab list
    int32_t*  d_prime_ntouch  = nullptr; // [1] atomic counter (self-cleaning)
    int32_t   max_slots       = 0;
    int32_t   V_local         = 0;
    int32_t   vocab_off       = 0;
    int32_t   rank            = kRankHigh;

    __host__ __device__ __forceinline__ bool valid() const noexcept {
        return d_F != nullptr && d_b != nullptr && max_slots > 0 &&
               V_local > 0 && (rank == kRankLow || rank == kRankHigh);
    }

    __host__ __device__ __forceinline__ size_t slot_stride_F() const noexcept {
        return static_cast<size_t>(V_local) * static_cast<size_t>(rank);
    }

    __host__ __device__ __forceinline__ size_t slot_stride_b() const noexcept {
        return static_cast<size_t>(V_local);
    }

    __host__ __device__ __forceinline__ uint16_t* slot_F(int32_t slot_id) const noexcept {
        return d_F + static_cast<size_t>(slot_id) * slot_stride_F();
    }

    __host__ __device__ __forceinline__ uint16_t* slot_b(int32_t slot_id) const noexcept {
        return d_b + static_cast<size_t>(slot_id) * slot_stride_b();
    }
};

// ============================================================================
// Kernel 1: Fast Coalesced Slot Reset (`< 4 us` on GB10)
// ============================================================================

__global__ void rt_hfd_reset_slot_kernel(
    uint16_t* __restrict__ F_slot, // [V_local * rank]
    uint16_t* __restrict__ b_slot, // [V_local]
    size_t f_elems,
    size_t b_elems
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    if ((reinterpret_cast<uintptr_t>(F_slot) & 15u) == 0u) {
        const size_t f_u4 = f_elems >> 3;
        uint4* F4 = reinterpret_cast<uint4*>(F_slot);
        for (size_t i = tid; i < f_u4; i += stride) {
            F4[i] = zero4;
        }
        const size_t f_tail = f_u4 << 3;
        for (size_t i = f_tail + tid; i < f_elems; i += stride) {
            F_slot[i] = 0u;
        }
    } else {
        for (size_t i = tid; i < f_elems; i += stride) {
            F_slot[i] = 0u;
        }
    }

    if ((reinterpret_cast<uintptr_t>(b_slot) & 15u) == 0u) {
        const size_t b_u4 = b_elems >> 3;
        uint4* b4 = reinterpret_cast<uint4*>(b_slot);
        for (size_t i = tid; i < b_u4; i += stride) {
            b4[i] = zero4;
        }
        const size_t b_tail = b_u4 << 3;
        for (size_t i = b_tail + tid; i < b_elems; i += stride) {
            b_slot[i] = 0u;
        }
    } else {
        for (size_t i = tid; i < b_elems; i += stride) {
            b_slot[i] = 0u;
        }
    }
}

inline cudaError_t reset_slot(
    const HfdSlotBankView& bank,
    int32_t slot_id,
    cudaStream_t stream
) {
    if (!bank.valid() || slot_id < 0 || slot_id >= bank.max_slots) {
        return cudaErrorInvalidValue;
    }
    const size_t f_elems = bank.slot_stride_F();
    const size_t b_elems = bank.slot_stride_b();
    const int grid = 96; // 2 CTAs/SM on 48-SM GB10
    rt_hfd_reset_slot_kernel<<<grid, 256, 0, stream>>>(
        bank.slot_F(slot_id), bank.slot_b(slot_id), f_elems, b_elems);
    return cudaGetLastError();
}

// ============================================================================
// Kernel 2: Sharp-Wave Ripple (SWR) Prompt Priming (`0 B` RoCE, `< 10 us`)
// ============================================================================

__global__ void rt_hfd_prime_count_kernel(
    const int32_t* __restrict__ prompt_tokens,
    int32_t num_tokens,
    int32_t vocab_off,
    int32_t V_local,
    int32_t* __restrict__ d_counts,
    int32_t* __restrict__ d_touched,
    int32_t* __restrict__ d_ntouch
) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int stride = static_cast<int>(gridDim.x) * blockDim.x;
    for (int i = idx; i < num_tokens; i += stride) {
        const int32_t tok = prompt_tokens[i];
        if (tok >= vocab_off && tok < vocab_off + V_local) {
            const int32_t v = tok - vocab_off;
            const int32_t old = atomicAdd(d_counts + v, 1);
            if (old == 0) {
                const int32_t pos = atomicAdd(d_ntouch, 1);
                if (pos < V_local) {
                    d_touched[pos] = v;
                }
            }
        }
    }
}

// Single-block self-cleaning apply kernel: applies exact SWR log-lift to touched
// local tokens, clears `d_counts[v] = 0`, and resets `*d_ntouch = 0` race-free!
__global__ void rt_hfd_prime_apply_kernel(
    uint16_t* __restrict__ b_slot,
    int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ d_touched,
    int32_t* __restrict__ d_ntouch,
    int32_t num_tokens,
    int32_t V_local,
    int32_t V_full,
    float prime_scale,
    float prime_min,
    float prime_max,
    float clamp_b
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int n_raw = *d_ntouch;
    const int n = (n_raw < 0) ? 0 : ((n_raw > V_local) ? V_local : n_raw);
    const double expected = static_cast<double>(num_tokens) / static_cast<double>(V_full);
    const double denom = expected + 1.0;

    for (int i = tid; i < n; i += blockDim.x) {
        const int32_t v = d_touched[i];
        const int32_t cnt = d_counts[v];
        d_counts[v] = 0; // self-clean for next prefill!
        if (cnt > 0) {
            const double lift = static_cast<double>(prime_scale) *
                                log((static_cast<double>(cnt) + 1.0) / denom);
            const float cur = bf16_bits_to_f32_safe(b_slot[v]);
            const float nxt = clamp_finite_f32(cur + static_cast<float>(lift), prime_min, prime_max);
            b_slot[v] = f32_to_bf16_bits_finite(clamp_finite_f32(nxt, -clamp_b, clamp_b));
        }
    }
    __syncthreads();
    if (tid == 0) {
        *d_ntouch = 0;
    }
}

inline cudaError_t prime_from_prompt_tokens(
    const HfdSlotBankView& bank,
    int32_t slot_id,
    const int32_t* d_prompt_tokens,
    int32_t num_tokens,
    int32_t V_full,
    const HfdConfig& raw_cfg,
    cudaStream_t stream
) {
    if (!bank.valid() || slot_id < 0 || slot_id >= bank.max_slots ||
        !bank.d_prime_counts || !bank.d_prime_touched || !bank.d_prime_ntouch) {
        return cudaErrorInvalidValue;
    }
    if (!d_prompt_tokens || num_tokens <= 0 || V_full <= 0) return cudaSuccess;
    HfdConfig cfg = raw_cfg;
    sanitize_config(cfg);
    if (!cfg.enabled) return cudaSuccess;

    const int blocks = (num_tokens + 255) / 256;
    const int grid = (blocks > 96) ? 96 : blocks;
    rt_hfd_prime_count_kernel<<<grid, 256, 0, stream>>>(
        d_prompt_tokens, num_tokens, bank.vocab_off, bank.V_local,
        bank.d_prime_counts, bank.d_prime_touched, bank.d_prime_ntouch);
    rt_hfd_prime_apply_kernel<<<1, 512, 0, stream>>>(
        bank.slot_b(slot_id), bank.d_prime_counts, bank.d_prime_touched, bank.d_prime_ntouch,
        num_tokens, bank.V_local, V_full,
        cfg.prime_scale, cfg.prime_min, cfg.prime_max, cfg.clamp_b);
    return cudaGetLastError();
}

// ============================================================================
// Kernel 3: Deterministic Zero-Weight Orthogonal Key Projection (Host == GPU)
//   Includes inline warp helper `hfd_project_key_warp<R>` callable directly
//   inside `dspark_markov_argmax_batched`!
// ============================================================================

template <int R>
__device__ __forceinline__ float hfd_warp_wht_and_norm(
    float val,
    int lane,
    bool& out_ok
) {
    static_assert(R == 16 || R == 32, "HFD rank must be 16 or 32");
    constexpr unsigned kMask = (R == 32) ? 0xFFFFFFFFu : 0x0000FFFFu;

    // Exact Walsh-Hadamard butterfly matching wht_inplace_cpu bit-for-bit!
    if (lane < R) {
        #pragma unroll
        for (int step = 1; step < R; step <<= 1) {
            const float partner = __shfl_xor_sync(kMask, val, step);
            val = (lane & step) ? (partner - val) : (val + partner);
        }
        val = hfd_isfinite_f32(val) ? val : 0.0f;
        float sq = val * val;
        #pragma unroll
        for (int step = 1; step < R; step <<= 1) {
            sq += __shfl_xor_sync(kMask, sq, step);
        }
        if (hfd_isfinite_f32(sq) && sq > 1e-12f) {
            out_ok = true;
            const float inv_n = __fdiv_rn(1.0f, sqrtf(sq));
            return val * inv_n;
        }
        out_ok = false;
        return 0.0f;
    }
    out_ok = false;
    return 0.0f;
}

// Inline warp helper: lanes 0..R-1 compute the exact unit-normalized key `k[lane]`
// from `mk_embed_row` (optional, dim `D_mk`) and `head_x_row` (optional, dim `H`).
template <int R>
__device__ __forceinline__ float hfd_project_key_warp(
    int32_t prev_tok,
    const uint16_t* __restrict__ mk_embed_row,
    int32_t D_mk,
    const uint16_t* __restrict__ head_x_row,
    int32_t H,
    int lane
) {
    static_assert(R == 16 || R == 32, "HFD rank must be 16 or 32");
    constexpr unsigned kMask = (R == 32) ? 0xFFFFFFFFu : 0x0000FFFFu;

    bool has_mk = false;
    float k_mk = 0.0f;
    if (mk_embed_row != nullptr && D_mk > 0) {
        float acc = 0.0f;
        if (lane < R) {
            for (int d = lane; d < D_mk; d += R) {
                const float x = bf16_bits_to_f32_safe(__ldg(mk_embed_row + d));
                acc = fmaf(det_rademacher_sign(kKeySaltMk, static_cast<uint32_t>(d)), x, acc);
            }
        }
        k_mk = hfd_warp_wht_and_norm<R>(acc, lane, has_mk);
    }

    bool has_ctx = false;
    float k_ctx = 0.0f;
    if (head_x_row != nullptr && H > 0) {
        float acc = 0.0f;
        if (lane < R) {
            for (int d = lane; d < H; d += R) {
                const float x = bf16_bits_to_f32_safe(__ldg(head_x_row + d));
                acc = fmaf(det_rademacher_sign(kKeySaltCtx, static_cast<uint32_t>(d)), x, acc);
            }
        }
        k_ctx = hfd_warp_wht_and_norm<R>(acc, lane, has_ctx);
    }

    if (lane >= R) return 0.0f;

    if (has_mk && has_ctx) {
        float blended = fmaf(0.6f, k_mk, 0.4f * k_ctx);
        float sq = blended * blended;
        #pragma unroll
        for (int step = 1; step < R; step <<= 1) {
            sq += __shfl_xor_sync(kMask, sq, step);
        }
        if (hfd_isfinite_f32(sq) && sq > 1e-12f) {
            return blended * __fdiv_rn(1.0f, sqrtf(sq));
        }
    } else if (has_mk) {
        return k_mk;
    } else if (has_ctx) {
        return k_ctx;
    }

    // Fallback: deterministic Rademacher unit vector from prev_tok
    const float inv_sqrt_r = __fdiv_rn(1.0f, sqrtf(static_cast<float>(R)));
    const uint64_t salt = kKeySaltTok ^
        (static_cast<uint64_t>(static_cast<uint32_t>(prev_tok)) * 0xD6E8FEB86659FD93ULL);
    return det_rademacher_sign(salt, static_cast<uint32_t>(lane)) * inv_sqrt_r;
}

// ============================================================================
// Kernel 4: Dopaminergic Surprise-Gated Online Distillation Update Kernel
//   Coalesced SUB = R/8 threads per vocab row (`uint4` = 8 BF16/thread):
//     * R=32 -> SUB=4 (8 vocab rows/warp, 64 rows/CTA, 512 B coalesced bursts)
//     * R=16 -> SUB=2 (16 vocab rows/warp, 128 rows/CTA, 512 B coalesced bursts)
//   `hfd_prob_from_logit` executes ONCE per (m, v) on lane `sub == 0` and
//   broadcasts `g_v` via `__shfl_sync` -> ~0.020-0.025 ms on GB10!
//
// Kernel 4b: Zero-Sync Async GPU-Direct Multi-Slot BlockVerify Update!
//   Reads `DeviceBlockVerifyR1Slot[b]` & `DeviceBlockVerifyResult[b]` directly
//   from GPU memory so `aux_stream_` runs BEFORE D2H sync finishes (0 ms critical path)!
// ============================================================================

template <int R>
__global__ __launch_bounds__(256, 4)
void rt_hfd_update_from_bv_device_kernel(
    HfdSlotBankView bank,
    const int32_t* __restrict__ slot_ids,                             // [B]
    const int32_t* __restrict__ verify_row_offsets,                   // [B]
    const int32_t* __restrict__ draft_row_offsets,                    // [B]
    const double* __restrict__ slot_inv_tp,                           // [B]
    const double* __restrict__ slot_inv_tq,                           // [B]
    const float* __restrict__ target_logits_local,                    // [*, V_local]
    const float* __restrict__ draft_logits_local,                     // [*, V_local]
    const ds41::bverify::DeviceBlockVerifyR1Slot* __restrict__ r1,    // [B]
    const ds41::bverify::DeviceBlockVerifyResult* __restrict__ res,   // [B]
    const float* __restrict__ slot_keys,                              // [*, R] (indexed by draft_row_offset + m)
    int32_t B,
    float eta_b,
    float eta_f,
    float decay_b,
    float decay_f,
    float clamp_b,
    float clamp_f,
    float surprise_min,
    float surprise_max,
    const int32_t* __restrict__ slot_k_neural = nullptr // Pass 19A: optional per-slot neural prefix cap (hybrid SAM!)
) {
    static_assert(R == 16 || R == 32, "HFD rank must be 16 or 32");
    constexpr int SUB = R >> 3;
    constexpr int ROWS_PER_WARP = 32 / SUB;
    constexpr int ROWS_PER_CTA  = 8 * ROWS_PER_WARP;

    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) return;
    const int32_t sid = slot_ids[b];
    if (sid < 0 || sid >= bank.max_slots) return;

    const auto& r1_b  = r1[b];
    const auto& res_b = res[b];
    int32_t k_b = (res_b.proposed_count < 0) ? 0
        : ((res_b.proposed_count > kMaxVerifiedRowsPerStep) ? kMaxVerifiedRowsPerStep : res_b.proposed_count);
    if (slot_k_neural != nullptr) {
        const int32_t kn = slot_k_neural[b];
        if (kn < k_b) k_b = (kn > 0) ? kn : 0;
    }
    const int32_t acc = (res_b.accepted_count < 0) ? 0
        : ((res_b.accepted_count > k_b) ? k_b : res_b.accepted_count);
    // Strictly causal verified neural rows: m = 0 .. min(accepted, k_b - 1) (<= accepted + 1 rows!)
    const int32_t m_eff = (acc < k_b) ? (acc + 1) : k_b;
    if (m_eff <= 0 || bank.V_local <= 0) return;

    const int tid         = static_cast<int>(threadIdx.x);
    const int wid         = tid >> 5;
    const int lane        = tid & 31;
    const int row_in_warp = lane / SUB;
    const int sub         = lane & (SUB - 1);

    __shared__ int32_t sm_t_row[kMaxVerifiedRowsPerStep];
    __shared__ int32_t sm_d_row[kMaxVerifiedRowsPerStep];
    __shared__ double  sm_itp;
    __shared__ double  sm_itq;
    __shared__ double  sm_lzp[kMaxVerifiedRowsPerStep];
    __shared__ double  sm_lzq[kMaxVerifiedRowsPerStep];
    __shared__ float   sm_eta_b[kMaxVerifiedRowsPerStep];
    __shared__ float   sm_eta_f[kMaxVerifiedRowsPerStep];
    __shared__ uint8_t sm_ok[kMaxVerifiedRowsPerStep];
    __shared__ float   sm_keys[kMaxVerifiedRowsPerStep][R];

    const int32_t v_off = verify_row_offsets[b];
    const int32_t d_off = draft_row_offsets[b];
    if (tid == 0) {
        sm_itp = slot_inv_tp[b];
        sm_itq = slot_inv_tq[b];
    }
    __syncthreads();

    if (tid < m_eff) {
        const double lzp = r1_b.log_z_p[tid];
        const double lzq = r1_b.log_z_q[tid];
        sm_t_row[tid] = v_off + tid;
        sm_d_row[tid] = d_off + tid;
        sm_lzp[tid]   = lzp;
        sm_lzq[tid]   = lzq;
        sm_ok[tid]    = (sm_t_row[tid] >= 0 && sm_d_row[tid] >= 0 &&
                         hfd_isfinite_f64(sm_itp) && (sm_itp > 0.0) &&
                         hfd_isfinite_f64(sm_itq) && (sm_itq > 0.0) &&
                         hfd_isfinite_f64(lzp) && hfd_isfinite_f64(lzq)) ? 1u : 0u;
        const float gate = compute_dopamine_surprise(
            tid, acc, r1_b.log_p_x[tid], r1_b.log_q_x[tid],
            res_b.residual_mass[tid], surprise_min, surprise_max);
        sm_eta_b[tid] = eta_b * gate;
        sm_eta_f[tid] = eta_f * gate;
    }
    const int total_k = m_eff * R;
    for (int i = tid; i < total_k; i += 256) {
        const int m = i / R;
        const int r = i - m * R;
        const size_t k_idx = static_cast<size_t>(d_off + m) * R + static_cast<size_t>(r);
        sm_keys[m][r] = clamp_finite_f32(slot_keys[k_idx], -2.0f, 2.0f);
    }
    __syncthreads();

    bool any_ok = false;
    #pragma unroll
    for (int m = 0; m < kMaxVerifiedRowsPerStep; ++m) {
        if (m < m_eff && sm_ok[m]) any_ok = true;
    }
    if (!any_ok) return;

    uint16_t* F_slot = bank.slot_F(sid);
    uint16_t* b_slot = bank.slot_b(sid);
    uint4* F_u4 = reinterpret_cast<uint4*>(F_slot);
    const uint64_t el = hfd_evict_last_pol();
    const uint64_t ef = hfd_evict_first_pol();
    const int src_lane = row_in_warp * SUB;
    const int r_base = sub << 3;
    const int V_local = bank.V_local;

    for (int v_cta = static_cast<int>(blockIdx.x) * ROWS_PER_CTA;
         v_cta < V_local;
         v_cta += static_cast<int>(gridDim.x) * ROWS_PER_CTA) {
        const int v = v_cta + wid * ROWS_PER_WARP + row_in_warp;
        const bool v_ok = (v < V_local);

        float df0 = 0.0f, df1 = 0.0f, df2 = 0.0f, df3 = 0.0f;
        float df4 = 0.0f, df5 = 0.0f, df6 = 0.0f, df7 = 0.0f;
        float db = 0.0f;

        #pragma unroll 1
        for (int m0 = 0; m0 < m_eff; m0 += SUB) {
            const int m_mine = m0 + sub;
            float g_mine = 0.0f;
            if (v_ok && m_mine < m_eff && sm_ok[m_mine]) {
                const float lp = hfd_ld_f32_hint(
                    target_logits_local + static_cast<size_t>(sm_t_row[m_mine]) * V_local + v, ef);
                const float lq = hfd_ld_f32_hint(
                    draft_logits_local + static_cast<size_t>(sm_d_row[m_mine]) * V_local + v, ef);
                g_mine = hfd_prob_from_logit(lp, sm_itp, sm_lzp[m_mine]) -
                         hfd_prob_from_logit(lq, sm_itq, sm_lzq[m_mine]);
            }
            #pragma unroll
            for (int s = 0; s < SUB; ++s) {
                const int m = m0 + s;
                if (m >= m_eff) break;
                if (!sm_ok[m]) continue;
                const float gv = __shfl_sync(0xFFFFFFFFu, g_mine, src_lane + s);
                if (v_ok) {
                    if (sub == 0) {
                        db = fmaf(sm_eta_b[m], gv, db);
                    }
                    const float fg = sm_eta_f[m] * gv;
                    df0 = fmaf(fg, sm_keys[m][r_base + 0], df0);
                    df1 = fmaf(fg, sm_keys[m][r_base + 1], df1);
                    df2 = fmaf(fg, sm_keys[m][r_base + 2], df2);
                    df3 = fmaf(fg, sm_keys[m][r_base + 3], df3);
                    df4 = fmaf(fg, sm_keys[m][r_base + 4], df4);
                    df5 = fmaf(fg, sm_keys[m][r_base + 5], df5);
                    df6 = fmaf(fg, sm_keys[m][r_base + 6], df6);
                    df7 = fmaf(fg, sm_keys[m][r_base + 7], df7);
                }
            }
        }

        if (v_ok) {
            const uint4 raw_f = hfd_ld_u4_hint(F_u4 + static_cast<size_t>(v) * SUB + sub, el);
            float f0, f1, f2, f3, f4, f5, f6, f7;
            hfd_unpack_u4_bf16_safe(raw_f, f0, f1, f2, f3, f4, f5, f6, f7);
            f0 = clamp_finite_f32(fmaf(decay_f, f0, df0), -clamp_f, clamp_f);
            f1 = clamp_finite_f32(fmaf(decay_f, f1, df1), -clamp_f, clamp_f);
            f2 = clamp_finite_f32(fmaf(decay_f, f2, df2), -clamp_f, clamp_f);
            f3 = clamp_finite_f32(fmaf(decay_f, f3, df3), -clamp_f, clamp_f);
            f4 = clamp_finite_f32(fmaf(decay_f, f4, df4), -clamp_f, clamp_f);
            f5 = clamp_finite_f32(fmaf(decay_f, f5, df5), -clamp_f, clamp_f);
            f6 = clamp_finite_f32(fmaf(decay_f, f6, df6), -clamp_f, clamp_f);
            f7 = clamp_finite_f32(fmaf(decay_f, f7, df7), -clamp_f, clamp_f);
            F_u4[static_cast<size_t>(v) * SUB + sub] =
                hfd_pack_u4_bf16_finite(f0, f1, f2, f3, f4, f5, f6, f7);
            if (sub == 0) {
                const float b_old = bf16_bits_to_f32_safe(hfd_ld_u16_hint(b_slot + v, el));
                const float b_new = clamp_finite_f32(fmaf(decay_b, b_old, db), -clamp_b, clamp_b);
                b_slot[v] = f32_to_bf16_bits_finite(b_new);
            }
        }
    }
}

inline cudaError_t launch_hfd_update_from_block_verify_device(
    const HfdSlotBankView& bank,
    const int32_t* d_slot_ids,
    const int32_t* d_verify_row_offsets,
    const int32_t* d_draft_row_offsets,
    const double* d_slot_inv_tp,
    const double* d_slot_inv_tq,
    const float* d_target_logits_local,
    const float* d_draft_logits_local,
    const ds41::bverify::DeviceBlockVerifyR1Slot* d_r1_slots,
    const ds41::bverify::DeviceBlockVerifyResult* d_bv_results,
    const float* d_slot_keys,
    int32_t num_slots,
    const HfdConfig& raw_cfg,
    cudaStream_t aux_stream,
    const int32_t* d_slot_k_neural = nullptr
) {
    if (!bank.valid() || num_slots <= 0) return cudaSuccess;
    if (!d_slot_ids || !d_verify_row_offsets || !d_draft_row_offsets ||
        !d_slot_inv_tp || !d_slot_inv_tq || !d_target_logits_local || !d_draft_logits_local ||
        !d_r1_slots || !d_bv_results || !d_slot_keys) {
        return cudaErrorInvalidValue;
    }
    HfdConfig cfg = raw_cfg;
    sanitize_config(cfg);
    if (!cfg.enabled) return cudaSuccess;

    const int rows_per_cta = (bank.rank == kRankLow) ? 128 : 64;
    const int needed = (bank.V_local + rows_per_cta - 1) / rows_per_cta;
    const int max_x = (num_slots == 1) ? 144 : ((144 + num_slots - 1) / num_slots);
    const int grid_x = (needed > max_x) ? max_x : needed;

    if (bank.rank == kRankLow) {
        rt_hfd_update_from_bv_device_kernel<kRankLow><<<dim3(grid_x, num_slots), 256, 0, aux_stream>>>(
            bank, d_slot_ids, d_verify_row_offsets, d_draft_row_offsets,
            d_slot_inv_tp, d_slot_inv_tq, d_target_logits_local, d_draft_logits_local,
            d_r1_slots, d_bv_results, d_slot_keys, num_slots,
            cfg.eta_b, cfg.eta_f, cfg.decay_b, cfg.decay_f,
            cfg.clamp_b, cfg.clamp_f, cfg.surprise_min, cfg.surprise_max,
            d_slot_k_neural);
    } else {
        rt_hfd_update_from_bv_device_kernel<kRankHigh><<<dim3(grid_x, num_slots), 256, 0, aux_stream>>>(
            bank, d_slot_ids, d_verify_row_offsets, d_draft_row_offsets,
            d_slot_inv_tp, d_slot_inv_tq, d_target_logits_local, d_draft_logits_local,
            d_r1_slots, d_bv_results, d_slot_keys, num_slots,
            cfg.eta_b, cfg.eta_f, cfg.decay_b, cfg.decay_f,
            cfg.clamp_b, cfg.clamp_f, cfg.surprise_min, cfg.surprise_max,
            d_slot_k_neural);
    }
    return cudaGetLastError();
}

// ============================================================================
// Inline Device Recall Helper (Callable Directly Inside `dspark_markov_argmax_batched`!)
//   Exact 0-ULP match with `HfdSlotCpu::recall_delta_one`!
// ============================================================================

template <int R>
__device__ __forceinline__ float hfd_recall_delta_row_inline(
    const uint16_t* __restrict__ b_slot, // [V_local] BF16
    const uint16_t* __restrict__ F_slot, // [V_local, R] BF16
    int32_t v,
    const float* __restrict__ k_row,     // [R] (typically in SMEM!)
    float max_delta_logit,
    uint64_t evict_last_policy
) {
    static_assert(R == 16 || R == 32, "HFD rank must be 16 or 32");
    constexpr int SUB = R >> 3;
    const uint4* F_u4 = reinterpret_cast<const uint4*>(F_slot) + static_cast<size_t>(v) * SUB;

    float p[SUB];
    #pragma unroll
    for (int s = 0; s < SUB; ++s) {
        const uint4 raw = hfd_ld_u4_hint(F_u4 + s, evict_last_policy);
        float f0, f1, f2, f3, f4, f5, f6, f7;
        hfd_unpack_u4_bf16_safe(raw, f0, f1, f2, f3, f4, f5, f6, f7);
        const int base = s << 3;
        float acc = 0.0f;
        acc = fmaf(f0, clamp_finite_f32(k_row[base + 0], -2.0f, 2.0f), acc);
        acc = fmaf(f1, clamp_finite_f32(k_row[base + 1], -2.0f, 2.0f), acc);
        acc = fmaf(f2, clamp_finite_f32(k_row[base + 2], -2.0f, 2.0f), acc);
        acc = fmaf(f3, clamp_finite_f32(k_row[base + 3], -2.0f, 2.0f), acc);
        acc = fmaf(f4, clamp_finite_f32(k_row[base + 4], -2.0f, 2.0f), acc);
        acc = fmaf(f5, clamp_finite_f32(k_row[base + 5], -2.0f, 2.0f), acc);
        acc = fmaf(f6, clamp_finite_f32(k_row[base + 6], -2.0f, 2.0f), acc);
        acc = fmaf(f7, clamp_finite_f32(k_row[base + 7], -2.0f, 2.0f), acc);
        p[s] = acc;
    }

    float dot = 0.0f;
    if constexpr (SUB == 4) {
        dot = (p[0] + p[1]) + (p[2] + p[3]);
    } else {
        dot = p[0] + p[1];
    }
    const float bv = bf16_bits_to_f32_safe(hfd_ld_u16_hint(b_slot + v, evict_last_policy));
    const float cap = (max_delta_logit > kMaxDeltaLogitHardCap) ? kMaxDeltaLogitHardCap
                    : ((max_delta_logit < 0.0f) ? 0.0f : max_delta_logit);
    return clamp_finite_f32(bv + dot, -cap, cap);
}

// ============================================================================
// Kernel 6: Fused Fast-Weight Recall Kernel (`< 0.015 ms` on GB10!)
//   Adds `delta_L[j, v] = clamp(b_s[v] + dot(F_s[v, :], k_j), -cap, +cap)`
//   to `d_draft_logits_local_[j, v]` in ONE coalesced L2-resident pass over `F_s`!
// ============================================================================

// Batched multi-slot recall at rollout step `j` (matches `dspark_markov_argmax_batched` layout `[bc * K, V_local]`!)
template <int R>
__global__ __launch_bounds__(256, 4)
void rt_hfd_add_logits_batched_kernel(
    HfdSlotBankView bank,
    const int32_t* __restrict__ slot_ids, // [bc]
    const float* __restrict__ keys,       // [bc, R]
    float* __restrict__ draft_logits,     // [bc * K, V_local]
    int32_t bc,
    int32_t K,
    int32_t j,
    float max_delta_logit
) {
    static_assert(R == 16 || R == 32, "HFD rank must be 16 or 32");
    constexpr int SUB = R >> 3;
    constexpr int ROWS_PER_WARP = 32 / SUB;
    constexpr int ROWS_PER_CTA  = 8 * ROWS_PER_WARP;

    const int bi = static_cast<int>(blockIdx.y);
    if (bi >= bc) return;
    const int32_t sid = slot_ids[bi];
    if (sid < 0 || sid >= bank.max_slots) return;

    const int tid         = static_cast<int>(threadIdx.x);
    const int wid         = tid >> 5;
    const int lane        = tid & 31;
    const int row_in_warp = lane / SUB;
    const int sub         = lane & (SUB - 1);

    __shared__ float sm_k[R];
    if (tid < R) {
        sm_k[tid] = clamp_finite_f32(keys[static_cast<size_t>(bi) * R + tid], -2.0f, 2.0f);
    }
    __syncthreads();

    const uint64_t el = hfd_evict_last_pol();
    const uint4* F_u4 = reinterpret_cast<const uint4*>(bank.slot_F(sid));
    const uint16_t* b_slot = bank.slot_b(sid);
    float* row_out = draft_logits + static_cast<size_t>(bi * K + j) * static_cast<size_t>(bank.V_local);
    const int r_base = sub << 3;
    const float cap = (max_delta_logit > kMaxDeltaLogitHardCap) ? kMaxDeltaLogitHardCap
                    : ((max_delta_logit < 0.0f) ? 0.0f : max_delta_logit);

    for (int v_cta = static_cast<int>(blockIdx.x) * ROWS_PER_CTA;
         v_cta < bank.V_local;
         v_cta += static_cast<int>(gridDim.x) * ROWS_PER_CTA) {
        const int v = v_cta + wid * ROWS_PER_WARP + row_in_warp;
        const bool v_ok = (v < bank.V_local);

        float acc = 0.0f;
        float bv = 0.0f;
        if (v_ok) {
            const uint4 raw = hfd_ld_u4_hint(F_u4 + static_cast<size_t>(v) * SUB + sub, el);
            float f0, f1, f2, f3, f4, f5, f6, f7;
            hfd_unpack_u4_bf16_safe(raw, f0, f1, f2, f3, f4, f5, f6, f7);
            acc = fmaf(f0, sm_k[r_base + 0], acc);
            acc = fmaf(f1, sm_k[r_base + 1], acc);
            acc = fmaf(f2, sm_k[r_base + 2], acc);
            acc = fmaf(f3, sm_k[r_base + 3], acc);
            acc = fmaf(f4, sm_k[r_base + 4], acc);
            acc = fmaf(f5, sm_k[r_base + 5], acc);
            acc = fmaf(f6, sm_k[r_base + 6], acc);
            acc = fmaf(f7, sm_k[r_base + 7], acc);
            if (sub == 0) {
                bv = bf16_bits_to_f32_safe(hfd_ld_u16_hint(b_slot + v, el));
            }
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if constexpr (SUB == 4) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        }
        if (v_ok && sub == 0) {
            const float cur = row_out[v];
            if (hfd_isfinite_f32(cur)) {
                row_out[v] = cur + clamp_finite_f32(bv + acc, -cap, cap);
            }
        }
    }
}

inline cudaError_t launch_hfd_add_logits_batched(
    const HfdSlotBankView& bank,
    const int32_t* d_slot_ids,
    const float* d_keys,
    float* d_draft_logits_local,
    int32_t bc,
    int32_t K,
    int32_t j,
    const HfdConfig& raw_cfg,
    cudaStream_t stream
) {
    if (!bank.valid() || !d_slot_ids || !d_keys || !d_draft_logits_local || bc <= 0 || K <= 0 || j < 0 || j >= K) {
        return cudaSuccess;
    }
    HfdConfig cfg = raw_cfg;
    sanitize_config(cfg);
    if (!cfg.enabled) return cudaSuccess;

    const int rows_per_cta = (bank.rank == kRankLow) ? 128 : 64;
    const int needed = (bank.V_local + rows_per_cta - 1) / rows_per_cta;
    const int max_x = (bc == 1) ? 144 : ((144 + bc - 1) / bc);
    const int grid_x = (needed > max_x) ? max_x : needed;

    if (bank.rank == kRankLow) {
        rt_hfd_add_logits_batched_kernel<kRankLow><<<dim3(grid_x, bc), 256, 0, stream>>>(
            bank, d_slot_ids, d_keys, d_draft_logits_local, bc, K, j, cfg.max_delta_logit);
    } else {
        rt_hfd_add_logits_batched_kernel<kRankHigh><<<dim3(grid_x, bc), 256, 0, stream>>>(
            bank, d_slot_ids, d_keys, d_draft_logits_local, bc, K, j, cfg.max_delta_logit);
    }
    return cudaGetLastError();
}

// ============================================================================
// RAII Device Bank Wrapper (Owns GPU Allocations for `Ds41Tp4Runtime`)
// ============================================================================

class HfdDeviceBank {
public:
    HfdDeviceBank() = default;
    ~HfdDeviceBank() { destroy(); }

    HfdDeviceBank(const HfdDeviceBank&) = delete;
    HfdDeviceBank& operator=(const HfdDeviceBank&) = delete;

    cudaError_t init(int32_t max_slots, int32_t V_local, int32_t vocab_off, int32_t rank = kRankHigh) {
        destroy();
        if (max_slots <= 0 || max_slots > kMaxSlots || V_local <= 0 || vocab_off < 0) {
            return cudaErrorInvalidValue;
        }
        const int32_t r = (rank <= kRankLow) ? kRankLow : kRankHigh;
        const size_t f_bytes = static_cast<size_t>(max_slots) * static_cast<size_t>(V_local) *
                               static_cast<size_t>(r) * sizeof(uint16_t);
        const size_t b_bytes = static_cast<size_t>(max_slots) * static_cast<size_t>(V_local) *
                               sizeof(uint16_t);
        const size_t p_bytes = static_cast<size_t>(V_local) * sizeof(int32_t);

        cudaError_t err = cudaMalloc(&view_.d_F, f_bytes);
        if (err != cudaSuccess) { destroy(); return err; }
        err = cudaMalloc(&view_.d_b, b_bytes);
        if (err != cudaSuccess) { destroy(); return err; }
        err = cudaMalloc(&view_.d_prime_counts, p_bytes);
        if (err != cudaSuccess) { destroy(); return err; }
        err = cudaMalloc(&view_.d_prime_touched, p_bytes);
        if (err != cudaSuccess) { destroy(); return err; }
        err = cudaMalloc(&view_.d_prime_ntouch, sizeof(int32_t));
        if (err != cudaSuccess) { destroy(); return err; }

        err = cudaMemset(view_.d_F, 0, f_bytes);
        if (err != cudaSuccess) { destroy(); return err; }
        err = cudaMemset(view_.d_b, 0, b_bytes);
        if (err != cudaSuccess) { destroy(); return err; }
        err = cudaMemset(view_.d_prime_counts, 0, p_bytes);
        if (err != cudaSuccess) { destroy(); return err; }
        err = cudaMemset(view_.d_prime_ntouch, 0, sizeof(int32_t));
        if (err != cudaSuccess) { destroy(); return err; }

        view_.max_slots = max_slots;
        view_.V_local   = V_local;
        view_.vocab_off = vocab_off;
        view_.rank      = r;
        return cudaSuccess;
    }

    void destroy() noexcept {
        if (view_.d_F)             { cudaFree(view_.d_F);             view_.d_F = nullptr; }
        if (view_.d_b)             { cudaFree(view_.d_b);             view_.d_b = nullptr; }
        if (view_.d_prime_counts)  { cudaFree(view_.d_prime_counts);  view_.d_prime_counts = nullptr; }
        if (view_.d_prime_touched) { cudaFree(view_.d_prime_touched); view_.d_prime_touched = nullptr; }
        if (view_.d_prime_ntouch)  { cudaFree(view_.d_prime_ntouch);  view_.d_prime_ntouch = nullptr; }
        view_.max_slots = 0;
        view_.V_local   = 0;
        view_.vocab_off = 0;
    }

    const HfdSlotBankView& view() const noexcept { return view_; }
    bool valid() const noexcept { return view_.valid(); }

    cudaError_t reset_slot(int32_t slot_id, cudaStream_t stream) const {
        return ds41::hfd::reset_slot(view_, slot_id, stream);
    }

private:
    HfdSlotBankView view_{};
};

} // namespace ds41::hfd
