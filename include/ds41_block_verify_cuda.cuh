#pragma once
// ============================================================================
// include/ds41_block_verify_cuda.cuh — GB10 sm_121a CUDA Kernels for Pass 8C/12C
//   Strict FP64 Distributed Exact Block Verification + GPU-Resident 2-Round
//   Merge Kernels (Zero Full-Vocab AllGather, CUDA Graph Capturable!)
//
// Kernels:
//  1. `rt_sharded_logsumexp_and_tok_part_kernel` + `_final_kernel`
//     (and fused p+q pair launcher `launch_sharded_logsumexp_pair`):
//       Exact FP32 `float4` Pass-1 max (0-ULP exact since inv_t > 0) + pure FP64
//       Pass-2 `exp(dx)` (zero heuristic cutoffs, zero FP32 `expf`, zero FP32
//       truncation of `inv_temp`) + deterministic FP64 pairwise reduction trees
//       so W=1 and W=4 agree to <= 1e-13!
//  2. `rt_sharded_residual_gumbel_argmax_part_kernel` + `_final_kernel`
//     (wrapper: `launch_sharded_residual_gumbel_argmax`):
//       Single-pass pure-FP64 fused kernel over sharded `V_local` computing:
//         - Exact FP64 local residual mass `S_local = sum_{v} max(0, w * p(v) - q(v))`
//           using `-expm1(b - a)` and `exp(a)` (no FP32 `expf`/`expm1f`, no heuristic
//           mass cutoffs, no FP32 truncation of `inv_tp` or `inv_tq`)
//         - Exact 0-ULP Philox4x32 Gumbel-Max winner over `log(w*p(v) - q(v)) + g_v`
//           (domain `BVR1`) with exact 64-bit FP64 CTA lower-bound pruning so deep-tail
//           positive residuals (`a <= -745`) are NEVER dropped and NEVER trigger an
//           unconditional target draw, OR exact bonus-token Gumbel-Max over
//           `L_p(v)/T + g_v` (domain `BVB1`) when `draft_row_idx[r] < 0`!
//  3. `bv_merge4_lse_compute_w_kernel` & `bv_merge4_choose_depth_and_token_kernel`
//     (CUDA Graph capturable GPU-resident 2-round distributed merge kernels):
//       Eliminate both host D2H/CPU-merge/H2D round-trips by computing global
//       FP64 `logZ_p`, `logZ_q`, `log_w[0..K]`, `w[0..K]`, causal `u_acc`, and
//       exact `decide_block_accept_depth` with `-expm1(log_w)` completely on GPU,
//       writing a compact `[B]` `DeviceBlockVerifyResult` for 1 single tiny D2H!
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_ot_fork_exact.hpp"
#include "ds41_stochastic_sam.hpp"
#include "ds41_propcal.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace ds41 {
namespace bverify {

static constexpr int kBvSplitParts = 16; // up to 16 CTAs/row -> 2 CTAs/SM saturation on 48-SM GB10!

// Exact order-preserving bijection between IEEE-754 double [-inf, +inf] and unsigned long long.
// Used for lock-free 64-bit FP64 atomicMax lower-bound pruning across CTA threads.
__device__ __forceinline__ unsigned long long bv_double_to_ordered_ull(double d) {
    const unsigned long long u = static_cast<unsigned long long>(__double_as_longlong(d));
    return (u & 0x8000000000000000ULL) ? (~u) : (u ^ 0x8000000000000000ULL);
}

__device__ __forceinline__ double bv_ordered_ull_to_double(unsigned long long ord) {
    const unsigned long long u = (ord & 0x8000000000000000ULL)
        ? (ord ^ 0x8000000000000000ULL)
        : (~ord);
    return __longlong_as_double(static_cast<long long>(u));
}

// Pass 13 audit P1-3: Block-scoped relaxed atomic shared-memory helpers so concurrent
// reads/updates of `sm_cta_ord` are 100% data-race-free under Compute Sanitizer Racecheck!
__device__ __forceinline__ unsigned long long bv_ld_shared_relaxed_ull(
    const unsigned long long* ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    unsigned long long val;
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ld.relaxed.cta.shared.u64 %0, [%1];" : "=l"(val) : "r"(smem_addr));
    return val;
#else
    return atomicAdd(const_cast<unsigned long long*>(ptr), 0ULL);
#endif
}

__device__ __forceinline__ void bv_atomic_max_shared_ull(
    unsigned long long* ptr,
    unsigned long long val
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)
    atomicMax_block(ptr, val);
#else
    atomicMax(ptr, val);
#endif
}

// ============================================================================
// Kernel 1: Strict FP64 Fused Pair (Target p + Draft q) or Single Sharded LSE + Tok
//   Grid: dim3(n_parts, total_rows), Block: 256
//   When `logits_b != nullptr`, rows `[0..N)` read `logits_a`, rows `[N..2N)` read `logits_b`.
// ============================================================================

__global__ void rt_sharded_logsumexp_and_tok_part_kernel(
    const float* __restrict__ logits_a,     // [*, V_local]
    const float* __restrict__ logits_b,     // optional [*, V_local] (nullptr => single buffer)
    const int32_t* __restrict__ row_idx_a,  // [N]
    const int32_t* __restrict__ row_idx_b,  // optional [N]
    const int32_t* __restrict__ tok_ids,    // [N] global drafted token IDs
    const double* __restrict__ inv_temps_a, // [N] exact FP64 1.0 / T_a
    const double* __restrict__ inv_temps_b, // optional [N] exact FP64 1.0 / T_b
    ShardLogSumExpTok* __restrict__ d_part, // [total_rows * n_parts]
    int N,
    int V_local,
    int vocab_off,
    int n_parts
) {
    const int part = static_cast<int>(blockIdx.x);
    const int r_all = static_cast<int>(blockIdx.y);
    const bool is_b = (logits_b != nullptr) && (r_all >= N);
    const int r = is_b ? (r_all - N) : r_all;
    if (r >= N || part >= n_parts) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* base_logits = is_b ? logits_b : logits_a;
    const int row = is_b ? row_idx_b[r] : row_idx_a[r];
    if (row < 0 || base_logits == nullptr) {
        // Pass 15M / 19A: PointMass SAM depth (q = 1[v == sam_tok]) — never touch draft_logits_local!
        if (tid == 0) {
            ShardLogSumExpTok out{};
            out.max_x = 0.0;
            out.sum_exp = (part == 0) ? 1.0 : 0.0;
            out.tok_found = 0;
            out.tok_logit = -static_cast<double>(INFINITY);
            d_part[r_all * n_parts + part] = out;
        }
        return;
    }
    const double inv_t = is_b ? inv_temps_b[r] : inv_temps_a[r];
    const bool valid_t = isfinite(inv_t) && (inv_t > 0.0);
    const float* row_ptr = base_logits + static_cast<size_t>(row) * static_cast<size_t>(V_local);

    const int chunk = (V_local + n_parts - 1) / n_parts;
    const int v_start = part * chunk;
    const int v_end = min(V_local, v_start + chunk);

    // Pass 1: Pure FP32 max_lf (0-ULP exact since inv_t > 0 => max(double(L)*inv_t) == double(max(L))*inv_t!)
    float local_max_f = -INFINITY;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
    if (valid_t) {
        if (aligned4) {
            const int v4_start = (v_start + 3) & ~3;
            const int v4_end = v_end & ~3;
            for (int v = v_start + tid; v < min(v4_start, v_end); v += 256) {
                const float lf = row_ptr[v];
                if (isfinite(lf) && lf > local_max_f) local_max_f = lf;
            }
            const float4* p4 = reinterpret_cast<const float4*>(row_ptr);
            for (int idx4 = (v4_start >> 2) + tid; idx4 < (v4_end >> 2); idx4 += 256) {
                const float4 q = p4[idx4];
                if (isfinite(q.x) && q.x > local_max_f) local_max_f = q.x;
                if (isfinite(q.y) && q.y > local_max_f) local_max_f = q.y;
                if (isfinite(q.z) && q.z > local_max_f) local_max_f = q.z;
                if (isfinite(q.w) && q.w > local_max_f) local_max_f = q.w;
            }
            for (int v = max(v4_end, v_start) + tid; v < v_end; v += 256) {
                const float lf = row_ptr[v];
                if (isfinite(lf) && lf > local_max_f) local_max_f = lf;
            }
        } else {
            for (int v = v_start + tid; v < v_end; v += 256) {
                const float lf = row_ptr[v];
                if (isfinite(lf) && lf > local_max_f) local_max_f = lf;
            }
        }
    }

    // Deterministic warp + 8-warp shared max reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max_f = fmaxf(local_max_f, __shfl_xor_sync(0xFFFFFFFFu, local_max_f, off));
    }
    __shared__ float sm_mf[8];
    if (lane == 0) sm_mf[warp] = local_max_f;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sm_mf[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        }
        if (lane == 0) sm_mf[0] = m;
    }
    __syncthreads();

    const float part_max_f = sm_mf[0];
    const bool has_max = valid_t && isfinite(part_max_f);
    const double part_max = has_max ? (static_cast<double>(part_max_f) * inv_t) : -1e300;

    // Pass 2: Strict pure-FP64 sum of exp(double(lf) * inv_t - part_max) for all dx > -745.0
    //   - ZERO heuristic cutoffs (-46 / -13 eliminated!)
    //   - ZERO FP32 expf / FP32 inv_t truncation!
    //   - Matches CPU `compute_shard_lse_and_tok_cpu` to near machine epsilon (<= 1e-13)!
    double local_sum = 0.0;
    if (has_max) {
        auto accum_one = [&](float lf) {
            if (isfinite(lf)) {
                const double dx = static_cast<double>(lf) * inv_t - part_max;
                if (dx > -745.0) {
                    local_sum += exp(dx);
                }
            }
        };
        if (aligned4) {
            const int v4_start = (v_start + 3) & ~3;
            const int v4_end = v_end & ~3;
            for (int v = v_start + tid; v < min(v4_start, v_end); v += 256) accum_one(row_ptr[v]);
            const float4* p4 = reinterpret_cast<const float4*>(row_ptr);
            for (int idx4 = (v4_start >> 2) + tid; idx4 < (v4_end >> 2); idx4 += 256) {
                const float4 q = p4[idx4];
                accum_one(q.x);
                accum_one(q.y);
                accum_one(q.z);
                accum_one(q.w);
            }
            for (int v = max(v4_end, v_start) + tid; v < v_end; v += 256) accum_one(row_ptr[v]);
        } else {
            for (int v = v_start + tid; v < v_end; v += 256) accum_one(row_ptr[v]);
        }
    }

    // Deterministic FP64 butterfly warp reduction + fixed-order pairwise 8-warp binary tree
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    }
    __shared__ double sm_sd[8];
    if (lane == 0) sm_sd[warp] = local_sum;
    __syncthreads();

    if (tid == 0) {
        const double s01 = sm_sd[0] + sm_sd[1];
        const double s23 = sm_sd[2] + sm_sd[3];
        const double s45 = sm_sd[4] + sm_sd[5];
        const double s67 = sm_sd[6] + sm_sd[7];
        const double tot_s = (s01 + s23) + (s45 + s67);
        ShardLogSumExpTok out{};
        out.max_x = part_max;
        out.sum_exp = tot_s;
        if (part == 0) {
            const int32_t tk = tok_ids[r];
            if (tk >= vocab_off && tk < vocab_off + V_local) {
                out.tok_found = 1;
                const float lf = row_ptr[tk - vocab_off];
                out.tok_logit = isfinite(lf) ? static_cast<double>(lf) : -static_cast<double>(INFINITY);
            }
        }
        d_part[r_all * n_parts + part] = out;
    }
}

__global__ void rt_sharded_logsumexp_and_tok_final_kernel(
    const ShardLogSumExpTok* __restrict__ d_part, // [total_rows * n_parts]
    ShardLogSumExpTok* __restrict__ d_out,        // [total_rows]
    int total_rows,
    int n_parts
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= total_rows || threadIdx.x != 0) return;

    const ShardLogSumExpTok* base = d_part + r * n_parts;
    double ms[kBvSplitParts];
    double ss[kBvSplitParts];
    const int np = (n_parts < 1) ? 1 : ((n_parts > kBvSplitParts) ? kBvSplitParts : n_parts);
    for (int p = 0; p < np; ++p) {
        ms[p] = base[p].max_x;
        ss[p] = base[p].sum_exp;
    }
    // Deterministic balanced pairwise FP64 logsumexp reduction tree
    int cur = np;
    while (cur > 1) {
        const int half = cur >> 1;
        for (int i = 0; i < half; ++i) {
            merge_logsumexp2(ms[2 * i], ss[2 * i], ms[2 * i + 1], ss[2 * i + 1], ms[i], ss[i]);
        }
        if (cur & 1) {
            ms[half] = ms[cur - 1];
            ss[half] = ss[cur - 1];
            cur = half + 1;
        } else {
            cur = half;
        }
    }

    ShardLogSumExpTok out{};
    out.max_x = ms[0];
    out.sum_exp = ss[0];
    out.tok_found = base[0].tok_found;
    out.tok_logit = base[0].tok_logit;
    d_out[r] = out;
}

// ============================================================================
// Kernel 2: Strict FP64 Fused Sharded Residual Mass + Residual/Bonus Gumbel-Max
//   Grid: dim3(n_parts, N), Block: 256
//
// Pure FP64 `a`, `b`, `-expm1(b - a)`, `exp(a)`, and 64-bit FP64 CTA lower-bound
// pruning:
//   - NEVER truncates `inv_tp` or `inv_tq` to FP32
//   - ZERO heuristic probability-mass cutoffs (-46 / -13) and ZERO `expf`/`expm1f`
//   - NEVER drops a positive residual in deep tails (`a <= -745` or tiny `log_w`)
//   - Deterministic FP64 reduction trees -> W=1 == W=4 to <= 1e-13!
// ============================================================================

__global__ void rt_sharded_residual_gumbel_argmax_part_kernel(
    const float* __restrict__ target_logits_local, // [*, V_local]
    const float* __restrict__ draft_logits_local,  // [*, V_local]
    const int32_t* __restrict__ target_row_idx,    // [N]
    const int32_t* __restrict__ draft_row_idx,     // [N] (< 0 => bonus/target-only row)
    const double* __restrict__ inv_tp_arr,         // [N] exact FP64 1.0 / T_p
    const double* __restrict__ inv_tq_arr,         // [N] exact FP64 1.0 / T_q
    const double* __restrict__ log_w_arr,          // [N] exact FP64 log_w
    const double* __restrict__ log_z_p_arr,        // [N] exact FP64 logZ_p
    const double* __restrict__ log_z_q_arr,        // [N] exact FP64 logZ_q
    const uint64_t* __restrict__ seeds,            // [N]
    const uint64_t* __restrict__ positions,        // [N]
    ShardResidualCand* __restrict__ d_part,        // [N * n_parts]
    int N,
    int V_local,
    int vocab_off,
    int n_parts,
    uint32_t bonus_domain,
    const uint8_t* __restrict__ sam_kind_arr = nullptr,  // [N] 0=PureNeural, 1=Mixture, 2=PointMass
    const int32_t* __restrict__ sam_tok_arr  = nullptr,  // [N] global SAM token ID
    const double* __restrict__ sam_alpha_arr = nullptr,  // [N] mixture weight in (0, 1)
    const uint32_t* __restrict__ item_bonus_domain_arr = nullptr, // optional [N] per-row bonus domain
    const __nv_bfloat16* __restrict__ draft_base_b = nullptr, // optional [*, V_local] raw B_v (Pass 19C)
    const __nv_bfloat16* __restrict__ draft_mk_m   = nullptr, // optional [*, V_local] raw M_v (Pass 19C)
    ds41::propcal_p19c::PropCalMomentsShard* __restrict__ d_mom_part = nullptr, // optional [N * n_parts]
    double* __restrict__ d_psam_part = nullptr           // optional [N * n_parts] exact target p(sam_tok)
) {
    const int part = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (r >= N || part >= n_parts) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int t_row = target_row_idx[r];
    const int d_row = draft_row_idx[r];
    const uint8_t skind = sam_kind_arr ? sam_kind_arr[r] : 0u;
    const int32_t s_tok = sam_tok_arr ? sam_tok_arr[r] : -1;
    const double s_alpha = sam_alpha_arr ? sam_alpha_arr[r] : 0.0;
    const double inv_tp = inv_tp_arr[r];
    const uint64_t seed = seeds[r];
    const uint64_t pos = positions[r];

    const float* p_ptr = target_logits_local + static_cast<size_t>(t_row) * static_cast<size_t>(V_local);
    const int chunk = (V_local + n_parts - 1) / n_parts;
    const int v_start = part * chunk;
    const int v_end = min(V_local, v_start + chunk);

    __shared__ unsigned long long sm_cta_ord;
    if (tid == 0) {
        sm_cta_ord = bv_double_to_ordered_ull(-static_cast<double>(INFINITY));
    }
    __syncthreads();

    double local_mass = 0.0;
    double best_s = -1e300;
    int32_t best_id = -1;
    // Pass 19C: Optional 10-scalar analytical moment accumulation (0 extra vocab passes!)
    const bool want_mom = (d_mom_part != nullptr);
    double m_pB = 0.0, m_pM = 0.0;
    double m_rB = 0.0, m_rM = 0.0, m_rBB = 0.0, m_rBM = 0.0, m_rMM = 0.0;
    double m_rU = 0.0, m_rUB = 0.0, m_rUM = 0.0;
    double local_psam = 0.0;

    // Exact global upper bound of -log(-log((bits52 + 0.5) * 2^-52)) is 36.7368006 < 37.0!
    constexpr double kMaxGumbelUb = 37.0;
    constexpr double kInv2p52 = 1.0 / 4503599627370496.0;

    if (skind == 2u) {
        // Pass 15M: Exact Point-Mass SAM residual (q(s_tok) = 1, q(v != s_tok) = 0, TVD = 0):
        //   - Strictly skips gid == s_tok (r = 0, immune to +1e-16 rounding when w*p(s_tok) ~= 1)
        //   - For gid != s_tok: r(v) = w * p(v) exactly (never reads draft_logits_local!)
        const double log_w = log_w_arr[r];
        const double log_zp = log_z_p_arr[r];
        const bool valid_params =
            isfinite(log_w) && (log_w > -1e290) &&
            isfinite(inv_tp) && (inv_tp > 0.0) &&
            isfinite(log_zp);
        if (valid_params) {
            for (int v = v_start + tid; v < v_end; v += 256) {
                const int32_t igid = vocab_off + v;
                if (igid == s_tok) continue;
                const float lp_f = p_ptr[v];
                if (!isfinite(lp_f)) continue;
                const double a = log_w + static_cast<double>(lp_f) * inv_tp - log_zp;
                if (!isfinite(a) || !(a > -1e290)) continue;
                if (a > -745.0) {
                    local_mass += exp(a);
                }
                const double cur_lb = bv_ordered_ull_to_double(bv_ld_shared_relaxed_ull(&sm_cta_ord));
                if (a + kMaxGumbelUb < cur_lb) continue;

                const uint32_t gid = static_cast<uint32_t>(igid);
                const uint64_t bits52 = philox_verify_u64(seed, pos, gid, kDomainVerifyResidual);
                const uint32_t hi24 = static_cast<uint32_t>(bits52 >> 28);
                if (hi24 < 0xFF0000u) {
                    const float u_hi = static_cast<float>(hi24 + 1u) * (1.0f / 16777216.0f);
                    const double g_ub = static_cast<double>(-__logf(-__logf(u_hi))) + 0.1;
                    if (a + g_ub < cur_lb) continue;
                }
                const double u = (static_cast<double>(bits52) + 0.5) * kInv2p52;
                const double sc = a + (-log(-log(u)));
                if (best_id < 0 || sc > best_s || (sc == best_s && igid < best_id)) {
                    best_s = sc;
                    best_id = igid;
                    if (sc > cur_lb) {
                        bv_atomic_max_shared_ull(&sm_cta_ord, bv_double_to_ordered_ull(sc));
                    }
                }
            }
        }
    } else if (d_row < 0) {
        // Bonus / target draw from p(v) using per-row or default `bonus_domain` in pure FP64
        const uint32_t row_bonus_dom = item_bonus_domain_arr ? item_bonus_domain_arr[r] : bonus_domain;
        for (int v = v_start + tid; v < v_end; v += 256) {
            const float lp_f = p_ptr[v];
            const double l = isfinite(lp_f) ? static_cast<double>(lp_f) : -1e300;
            const double base = l * inv_tp;
            const double cur_lb = bv_ordered_ull_to_double(bv_ld_shared_relaxed_ull(&sm_cta_ord));
            if (isfinite(lp_f) && (base + kMaxGumbelUb < cur_lb)) continue;

            const uint32_t gid = static_cast<uint32_t>(vocab_off + v);
            const uint64_t bits52 = philox_verify_u64(seed, pos, gid, row_bonus_dom);
            const uint32_t hi24 = static_cast<uint32_t>(bits52 >> 28);
            if (isfinite(lp_f) && hi24 < 0xFF0000u) {
                const float u_hi = static_cast<float>(hi24 + 1u) * (1.0f / 16777216.0f);
                const double g_ub = static_cast<double>(-__logf(-__logf(u_hi))) + 0.1;
                if (base + g_ub < cur_lb) continue;
            }
            const double u = (static_cast<double>(bits52) + 0.5) * kInv2p52;
            const double sc = base + (-log(-log(u)));
            const int32_t igid = static_cast<int32_t>(gid);
            if (best_id < 0 || sc > best_s || (sc == best_s && igid < best_id)) {
                best_s = sc;
                best_id = igid;
                if (sc > cur_lb) {
                    bv_atomic_max_shared_ull(&sm_cta_ord, bv_double_to_ordered_ull(sc));
                }
            }
        }
    } else {
        const float* q_ptr = draft_logits_local + static_cast<size_t>(d_row) * static_cast<size_t>(V_local);
        const double inv_tq = inv_tq_arr[r];
        const double log_w = log_w_arr[r];
        const double log_zp = log_z_p_arr[r];
        const double log_zq = log_z_q_arr[r];
        const bool is_mix = (skind == 1u) && (s_tok >= 0) && isfinite(s_alpha) &&
                            (s_alpha > 0.0) && (s_alpha < 1.0);
        const double log_1ma = is_mix ? log1p(-s_alpha) : 0.0;
        const double log_a   = is_mix ? log(s_alpha) : -static_cast<double>(INFINITY);
        const bool valid_params =
            (draft_logits_local != nullptr) &&
            isfinite(log_w) && (log_w > -1e290) &&
            isfinite(inv_tp) && (inv_tp > 0.0) &&
            isfinite(inv_tq) && (inv_tq > 0.0) &&
            isfinite(log_zp) && isfinite(log_zq);

        const bool collect_mom = want_mom && (draft_base_b != nullptr);
        const __nv_bfloat16* b_ptr = collect_mom
            ? (draft_base_b + static_cast<size_t>(d_row) * static_cast<size_t>(V_local))
            : nullptr;
        const __nv_bfloat16* m_ptr = (collect_mom && draft_mk_m != nullptr)
            ? (draft_mk_m + static_cast<size_t>(d_row) * static_cast<size_t>(V_local))
            : nullptr;

        if (valid_params) {
            for (int v = v_start + tid; v < v_end; v += 256) {
                const float lp_f = p_ptr[v];
                if (!isfinite(lp_f)) continue;
                const float lq_f = q_ptr[v];

                // 1. Exact pure-FP64 log-probabilities (bit-identical expression to CPU reference;
                //    inv_tp and inv_tq are NEVER truncated to FP32!)
                const double log_p_v = static_cast<double>(lp_f) * inv_tp - log_zp;
                const double a = log_w + log_p_v;
                const double b_dspark = isfinite(lq_f)
                    ? (static_cast<double>(lq_f) * inv_tq - log_zq)
                    : -static_cast<double>(INFINITY);
                double b = b_dspark;
                const int32_t gid_v = vocab_off + v;
                if (is_mix) {
                    const double term_d = (isfinite(b_dspark) && (b_dspark > -1e290))
                        ? (log_1ma + b_dspark)
                        : -static_cast<double>(INFINITY);
                    b = (gid_v == s_tok) ? ds41::stoch_sam::ssam_logaddexp(term_d, log_a) : term_d;
                    if (d_psam_part != nullptr && gid_v == s_tok && isfinite(log_p_v) && log_p_v > -745.0) {
                        local_psam = exp(log_p_v);
                    }
                }
                const bool in_U = isfinite(a) && (a > -1e290) && (a > b);

                if (collect_mom) {
                    const double fB = static_cast<double>(__bfloat162float(b_ptr[v])) * inv_tq;
                    const double fM = m_ptr ? (static_cast<double>(__bfloat162float(m_ptr[v])) * inv_tq) : 0.0;
                    const double p_v = (isfinite(log_p_v) && log_p_v > -745.0) ? exp(log_p_v) : 0.0;
                    const double r_v = (isfinite(b_dspark) && b_dspark > -745.0) ? exp(b_dspark) : 0.0;
                    m_pB  += p_v * fB;
                    m_pM  += p_v * fM;
                    m_rB  += r_v * fB;
                    m_rM  += r_v * fM;
                    m_rBB += r_v * fB * fB;
                    m_rBM += r_v * fB * fM;
                    m_rMM += r_v * fM * fM;
                    if (in_U) {
                        m_rU  += r_v;
                        m_rUB += r_v * fB;
                        m_rUM += r_v * fM;
                    }
                }

                if (!in_U) continue;

                // 2. Exact FP64 `-expm1(b - a)` (no FP32 `expm1f`/`expf`, no heuristic mass cutoffs!)
                double one_minus_e = 1.0;
                if (b > -1e290) {
                    const double diff = b - a; // strictly < 0.0
                    if (diff > -40.0) {
                        one_minus_e = -expm1(diff);
                    }
                }
                if (!(one_minus_e > 0.0)) continue;

                // 3. Exact FP64 linear residual mass (skip only IEEE-754 underflow a <= -745.0)
                if (a > -745.0) {
                    local_mass += exp(a) * one_minus_e;
                }

                // 4. Provably sound exact-FP64 Gumbel-max pruning:
                //    log_r = a + log(one_minus_e) <= a and g < 37.0 strictly.
                //    Because sm_cta_ord starts at -INFINITY, deep-tail positive residuals
                //    (even a <= -745) are NEVER pruned before a valid residual candidate exists!
                const double cur_lb = bv_ordered_ull_to_double(bv_ld_shared_relaxed_ull(&sm_cta_ord));
                if (a + kMaxGumbelUb < cur_lb) continue;

                const uint32_t gid = static_cast<uint32_t>(vocab_off + v);
                const uint64_t bits52 = philox_verify_u64(seed, pos, gid, kDomainVerifyResidual);
                const uint32_t hi24 = static_cast<uint32_t>(bits52 >> 28);
                if (hi24 < 0xFF0000u) {
                    const float u_hi = static_cast<float>(hi24 + 1u) * (1.0f / 16777216.0f);
                    const double g_ub = static_cast<double>(-__logf(-__logf(u_hi))) + 0.1;
                    if (a + g_ub < cur_lb) continue;
                }

                const double log_r = a + log(one_minus_e);
                const double u = (static_cast<double>(bits52) + 0.5) * kInv2p52;
                const double sc = log_r + (-log(-log(u)));
                const int32_t igid = static_cast<int32_t>(gid);
                if (best_id < 0 || sc > best_s || (sc == best_s && igid < best_id)) {
                    best_s = sc;
                    best_id = igid;
                    if (sc > cur_lb) {
                        bv_atomic_max_shared_ull(&sm_cta_ord, bv_double_to_ordered_ull(sc));
                    }
                }
            }
        }
    }

    // Deterministic FP64 butterfly warp reduction + fixed-order pairwise 8-warp binary tree
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_mass += __shfl_xor_sync(0xFFFFFFFFu, local_mass, off);
        const double os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
        const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
        if (oid >= 0 && (best_id < 0 || os > best_s || (os == best_s && oid < best_id))) {
            best_s = os;
            best_id = oid;
        }
    }
    __shared__ double sm_mass[8];
    __shared__ double sm_s[8];
    __shared__ int32_t sm_id[8];
    if (lane == 0) {
        sm_mass[warp] = local_mass;
        sm_s[warp] = best_s;
        sm_id[warp] = best_id;
    }
    __syncthreads();

    if (tid == 0) {
        const double m01 = sm_mass[0] + sm_mass[1];
        const double m23 = sm_mass[2] + sm_mass[3];
        const double m45 = sm_mass[4] + sm_mass[5];
        const double m67 = sm_mass[6] + sm_mass[7];
        const double tot_m = (m01 + m23) + (m45 + m67);

        double bs = -1e300;
        int32_t bid = -1;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int32_t oid = sm_id[w];
            if (oid >= 0 && (bid < 0 || sm_s[w] > bs || (sm_s[w] == bs && oid < bid))) {
                bs = sm_s[w];
                bid = oid;
            }
        }
        ShardResidualCand out{};
        out.res_mass = tot_m;
        out.res_score = (bid >= 0) ? bs : -1e300;
        out.res_id = bid;
        d_part[r * n_parts + part] = out;
    }

    if (want_mom || d_psam_part != nullptr) {
        __shared__ double sm_m[11][8];
        auto reduce_one_f64 = [&](double val, int slot) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
            }
            if (lane == 0) sm_m[slot][warp] = val;
        };
        if (want_mom) {
            reduce_one_f64(m_pB,  0);
            reduce_one_f64(m_pM,  1);
            reduce_one_f64(m_rB,  2);
            reduce_one_f64(m_rM,  3);
            reduce_one_f64(m_rBB, 4);
            reduce_one_f64(m_rBM, 5);
            reduce_one_f64(m_rMM, 6);
            reduce_one_f64(m_rU,  7);
            reduce_one_f64(m_rUB, 8);
            reduce_one_f64(m_rUM, 9);
        }
        if (d_psam_part != nullptr) {
            reduce_one_f64(local_psam, 10);
        }
        __syncthreads();
        if (tid == 0) {
            auto sum8 = [&](int slot) {
                return ((sm_m[slot][0] + sm_m[slot][1]) + (sm_m[slot][2] + sm_m[slot][3]))
                     + ((sm_m[slot][4] + sm_m[slot][5]) + (sm_m[slot][6] + sm_m[slot][7]));
            };
            if (want_mom) {
                ds41::propcal_p19c::PropCalMomentsShard ms{};
                ms.sum_p_fB  = sum8(0);
                ms.sum_p_fM  = sum8(1);
                ms.sum_r_fB  = sum8(2);
                ms.sum_r_fM  = sum8(3);
                ms.sum_r_fBB = sum8(4);
                ms.sum_r_fBM = sum8(5);
                ms.sum_r_fMM = sum8(6);
                ms.sum_rU    = sum8(7);
                ms.sum_rU_fB = sum8(8);
                ms.sum_rU_fM = sum8(9);
                d_mom_part[r * n_parts + part] = ms;
            }
            if (d_psam_part != nullptr) {
                d_psam_part[r * n_parts + part] = sum8(10);
            }
        }
    }
}

__global__ void rt_sharded_residual_gumbel_argmax_final_kernel(
    const ShardResidualCand* __restrict__ d_part, // [N * n_parts]
    ShardResidualCand* __restrict__ d_out,        // [N]
    int N,
    int n_parts,
    const ds41::propcal_p19c::PropCalMomentsShard* __restrict__ d_mom_part = nullptr,
    const double* __restrict__ d_psam_part = nullptr,
    ds41::propcal_p19c::R2PiggybackPacket* __restrict__ d_piggy_out = nullptr
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= N || threadIdx.x != 0) return;

    const ShardResidualCand* base = d_part + r * n_parts;
    double ms[kBvSplitParts];
    double best_s = -1e300;
    int32_t best_id = -1;
    const int np = (n_parts < 1) ? 1 : ((n_parts > kBvSplitParts) ? kBvSplitParts : n_parts);
    for (int p = 0; p < np; ++p) {
        ms[p] = base[p].res_mass;
        const int32_t id = base[p].res_id;
        if (id >= 0) {
            const double sc = base[p].res_score;
            if (best_id < 0 || sc > best_s || (sc == best_s && id < best_id)) {
                best_s = sc;
                best_id = id;
            }
        }
    }
    // Deterministic balanced pairwise FP64 mass sum tree
    int cur = np;
    while (cur > 1) {
        const int half = cur >> 1;
        for (int i = 0; i < half; ++i) {
            ms[i] = ms[2 * i] + ms[2 * i + 1];
        }
        if (cur & 1) {
            ms[half] = ms[cur - 1];
            cur = half + 1;
        } else {
            cur = half;
        }
    }

    ShardResidualCand out{};
    out.res_mass = ms[0];
    out.res_score = (best_id >= 0) ? best_s : -1e300;
    out.res_id = best_id;
    d_out[r] = out;

    if (d_piggy_out != nullptr) {
        ds41::propcal_p19c::R2PiggybackPacket pkt{};
        pkt.cand = out;
        pkt.moments = ds41::propcal_p19c::zero_moments();
        pkt.p_sam_target = 0.0;
        if (d_mom_part != nullptr) {
            const auto* mbase = d_mom_part + r * n_parts;
            ds41::propcal_p19c::PropCalMomentsShard mtmp[kBvSplitParts];
            for (int p = 0; p < np; ++p) mtmp[p] = mbase[p];
            int c2 = np;
            while (c2 > 1) {
                const int half = c2 >> 1;
                for (int i = 0; i < half; ++i) {
                    ds41::propcal_p19c::add_moments_inplace(mtmp[2 * i], mtmp[2 * i + 1]);
                    mtmp[i] = mtmp[2 * i];
                }
                if (c2 & 1) {
                    mtmp[half] = mtmp[c2 - 1];
                    c2 = half + 1;
                } else {
                    c2 = half;
                }
            }
            pkt.moments = mtmp[0];
        }
        if (d_psam_part != nullptr) {
            const double* pbase = d_psam_part + r * n_parts;
            double ps = 0.0;
            for (int p = 0; p < np; ++p) ps += pbase[p];
            pkt.p_sam_target = ps;
        }
        d_piggy_out[r] = pkt;
    }
}

// Pass 19C: Unpack W-rank piggybacked R2 AllGather packets into standard `d_all_res`
// + canonical rank-merged `PropCalMomentsShard` & `p_sam_target` (0 extra RoCE hops!).
__global__ void bv_unpack_r2_piggyback_kernel(
    const ds41::propcal_p19c::R2PiggybackPacket* __restrict__ d_all_piggy, // [W, N]
    ShardResidualCand* __restrict__ d_all_res,                             // [W, N]
    ds41::propcal_p19c::PropCalMomentsShard* __restrict__ d_merged_mom,    // [N]
    double* __restrict__ d_merged_psam,                                    // [N]
    int N,
    int world_size
) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (idx >= N) return;
    const int W = (world_size < 1) ? 1 : ((world_size > ds41::kMaxWorldSize) ? ds41::kMaxWorldSize : world_size);
    ds41::propcal_p19c::PropCalMomentsShard acc = ds41::propcal_p19c::zero_moments();
    double psam = 0.0;
    for (int r = 0; r < W; ++r) {
        const auto& pkt = d_all_piggy[r * N + idx];
        if (d_all_res) d_all_res[r * N + idx] = pkt.cand;
        ds41::propcal_p19c::add_moments_inplace(acc, pkt.moments);
        psam += pkt.p_sam_target;
    }
    if (d_merged_mom)  d_merged_mom[idx]  = acc;
    if (d_merged_psam) d_merged_psam[idx] = psam;
}

// ============================================================================
// Kernel 3 & 4 (Pass 12C): GPU-Resident 2-Round Distributed Block-Verify Merge
//   100% CUDA Graph Capturable (Zero Host Round-Trips Between Round 1 & Round 2!)
// ============================================================================

// Round-1 Merge Kernel (1 warp = 32 threads per slot `b`, CUDA Graph capturable!):
//   - Lanes 0..K-1:   merge target `p` 4-rank LSE packets in parallel
//   - Lanes 8..8+K-1: merge draft `q` 4-rank LSE packets in parallel
//   - Lanes 16..16+K: compute exact causal acceptance uniforms `u_acc[0..K]` in parallel
//   - Lane 0:         computes exact FP64 `w[0..K]`, `log_w[0..K]`, `token_accept_depth`
//   - Lanes 0..K:     populate flat Round-2 arrays (`d_r2_log_w`, `d_r2_logz_p`, `d_r2_logz_q`)
__global__ void bv_merge4_lse_compute_w_kernel(
    const ShardLogSumExpTok* __restrict__ d_all_lse, // [world_size, 2 * total_drafts]
    const double* __restrict__ d_inv_tp,             // [total_drafts] exact FP64 1/T_p
    const double* __restrict__ d_inv_tq,             // [total_drafts] exact FP64 1/T_q
    const uint64_t* __restrict__ d_slot_seeds,       // [B] per-slot step seed
    const uint64_t* __restrict__ d_slot_base_pos,    // [B] per-slot base_pos
    const int32_t* __restrict__ d_slot_k,            // optional [B] (nullptr => K_uniform)
    const int32_t* __restrict__ d_slot_draft_off,    // optional [B] (nullptr => b * K_uniform)
    const int32_t* __restrict__ d_slot_item_off,     // optional [B] (nullptr => b * (K_uniform + 1))
    DeviceBlockVerifyR1Slot* __restrict__ d_r1_out,  // [B] per-slot merged R1 state
    double* __restrict__ d_r2_log_w,                 // optional [total_block_items]
    double* __restrict__ d_r2_logz_p,                // optional [total_block_items]
    double* __restrict__ d_r2_logz_q,                // optional [total_block_items]
    int B,
    int K_uniform,
    int total_drafts,
    int world_size,
    const uint8_t* __restrict__ d_sam_kind = nullptr, // optional [total_drafts]
    const int32_t* __restrict__ d_sam_tok  = nullptr, // optional [total_drafts]
    const double* __restrict__ d_sam_alpha = nullptr, // optional [total_drafts]
    const int32_t* __restrict__ d_tok_ids  = nullptr  // optional [total_drafts]
) {
    const int b = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (b >= B || lane >= 32) return;

    const int raw_k = d_slot_k ? d_slot_k[b] : K_uniform;
    const int k_b = (raw_k < 0) ? 0 : ((raw_k > kBvMaxK) ? kBvMaxK : raw_k);
    const int draft_off = d_slot_draft_off ? d_slot_draft_off[b] : (b * K_uniform);
    const int item_off = d_slot_item_off ? d_slot_item_off[b] : (b * (K_uniform + 1));
    const int W = (world_size < 1) ? 1 : ((world_size > ds41::kMaxWorldSize) ? ds41::kMaxWorldSize : world_size);
    const int rank_stride = 2 * total_drafts;

    __shared__ double sm_lzp[kBvMaxK];
    __shared__ double sm_lzq[kBvMaxK];
    __shared__ double sm_lpx[kBvMaxK];
    __shared__ double sm_lqx[kBvMaxK];
    __shared__ double sm_w[kBvMaxK + 1];
    __shared__ double sm_lw[kBvMaxK + 1];
    __shared__ double sm_u[kBvMaxK + 1];

    if (lane < k_b) {
        const int idx = draft_off + lane;
        ShardLogSumExpTok sh_p[ds41::kMaxWorldSize];
        for (int r = 0; r < W; ++r) {
            sh_p[r] = d_all_lse[r * rank_stride + idx];
        }
        const MergedLogSumExpTok mp = merge_logsumexp_shards(sh_p, W, d_inv_tp[idx]);
        sm_lzp[lane] = mp.log_z;
        sm_lpx[lane] = mp.log_prob_tok;
    } else if (lane >= 8 && lane < 8 + k_b) {
        const int j = lane - 8;
        const int idx = draft_off + j;
        const uint8_t sk = d_sam_kind ? d_sam_kind[idx] : 0u;
        if (sk == 2u) {
            const int32_t xj = d_tok_ids ? d_tok_ids[idx] : -1;
            const int32_t st = d_sam_tok ? d_sam_tok[idx] : -1;
            sm_lzq[j] = 0.0;
            sm_lqx[j] = ds41::stoch_sam::log_q_point_mass(xj, st);
        } else {
            ShardLogSumExpTok sh_q[ds41::kMaxWorldSize];
            for (int r = 0; r < W; ++r) {
                sh_q[r] = d_all_lse[r * rank_stride + total_drafts + idx];
            }
            const MergedLogSumExpTok mq = merge_logsumexp_shards(sh_q, W, d_inv_tq[idx]);
            sm_lzq[j] = mq.log_z;
            if (sk == 1u && d_tok_ids && d_sam_tok && d_sam_alpha) {
                sm_lqx[j] = ds41::stoch_sam::log_q_mix(
                    mq.log_prob_tok, d_sam_alpha[idx], d_tok_ids[idx], d_sam_tok[idx]);
            } else {
                sm_lqx[j] = mq.log_prob_tok;
            }
        }
    } else if (lane >= 16 && lane <= 16 + k_b) {
        const int i = lane - 16;
        sm_u[i] = philox_verify_uniform_f64(
            d_slot_seeds[b], d_slot_base_pos[b], static_cast<uint32_t>(i), kDomainVerifyUniform);
    }
    __syncwarp();

    DeviceBlockVerifyR1Slot& r1 = d_r1_out[b];
    if (lane == 0) {
        compute_block_weights(sm_lpx, sm_lqx, k_b, sm_w, sm_lw);
        r1.k_slot = k_b;
        r1.token_accept_depth = decide_token_accept_depth_from_u(sm_lpx, sm_lqx, k_b, sm_u);
    }
    __syncwarp();

    if (lane < k_b) {
        r1.log_z_p[lane] = sm_lzp[lane];
        r1.log_z_q[lane] = sm_lzq[lane];
        r1.log_p_x[lane] = sm_lpx[lane];
        r1.log_q_x[lane] = sm_lqx[lane];
    }
    if (lane <= k_b) {
        r1.w[lane] = sm_w[lane];
        r1.log_w[lane] = sm_lw[lane];
        r1.u_acc[lane] = sm_u[lane];
        if (d_r2_log_w)  d_r2_log_w[item_off + lane]  = (lane < k_b) ? sm_lw[lane]  : 0.0;
        if (d_r2_logz_p) d_r2_logz_p[item_off + lane] = (lane < k_b) ? sm_lzp[lane] : 0.0;
        if (d_r2_logz_q) d_r2_logz_q[item_off + lane] = (lane < k_b) ? sm_lzq[lane] : 0.0;
    }
}

// Round-2 Merge & Decision Kernel (1 warp = 32 threads per slot `b`, CUDA Graph capturable!):
//   - Lanes 0..K: merge 4-rank residual/bonus candidates in parallel
//   - Lane 0:     runs exact `decide_block_accept_depth_from_u` with `-expm1(log_w)`
//   - Lanes 0..8: write compact `DeviceBlockVerifyResult` in parallel (1 single tiny D2H!)
__global__ void bv_merge4_choose_depth_and_token_kernel(
    const DeviceBlockVerifyR1Slot* __restrict__ d_r1_slots, // [B]
    const ShardResidualCand* __restrict__ d_all_res,        // [world_size, total_r2_items]
    const int32_t* __restrict__ d_slot_item_off,            // optional [B] (nullptr => b * (K_uniform + 1))
    DeviceBlockVerifyResult* __restrict__ d_results,        // [B]
    int B,
    int K_uniform,
    int total_block_items,
    int world_size,
    const int32_t* __restrict__ d_slot_fork_item_idx = nullptr // optional [B] (Pass 15J fork sibling R2 item idx)
) {
    const int b = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (b >= B || lane >= 32) return;

    const DeviceBlockVerifyR1Slot& r1 = d_r1_slots[b];
    DeviceBlockVerifyResult& out = d_results[b];
    const int k_b = (r1.k_slot < 0) ? 0 : ((r1.k_slot > kBvMaxK) ? kBvMaxK : r1.k_slot);
    const int item_off = d_slot_item_off ? d_slot_item_off[b] : (b * (K_uniform + 1));
    const int fork_idx = d_slot_fork_item_idx ? d_slot_fork_item_idx[b] : -1;
    const int W = (world_size < 1) ? 1 : ((world_size > ds41::kMaxWorldSize) ? ds41::kMaxWorldSize : world_size);

    __shared__ double sm_S[kBvMaxK + 1];
    __shared__ int32_t sm_tok[kBvMaxK + 1];
    __shared__ int32_t sm_fork_tok;

    if (lane <= k_b) {
        const int idx = item_off + lane;
        ShardResidualCand sh[ds41::kMaxWorldSize];
        for (int r = 0; r < W; ++r) {
            sh[r] = d_all_res[r * total_block_items + idx];
        }
        double sj = 0.0;
        int32_t tok = -1;
        merge_residual_shards(sh, W, (lane < k_b) ? &sj : nullptr, &tok, nullptr);
        sm_S[lane] = (lane < k_b) ? sj : 0.0;
        sm_tok[lane] = tok;
    } else if (lane == k_b + 1) {
        int32_t ftok = -1;
        if (fork_idx >= 0 && fork_idx < total_block_items) {
            ShardResidualCand sh[ds41::kMaxWorldSize];
            for (int r = 0; r < W; ++r) {
                sh[r] = d_all_res[r * total_block_items + fork_idx];
            }
            merge_residual_shards(sh, W, nullptr, &ftok, nullptr);
        }
        sm_fork_tok = ftok;
    }
    __syncwarp();

    if (lane == 0) {
        const int32_t tau = decide_block_accept_depth_from_u(
            r1.w, sm_S, k_b, r1.u_acc, r1.log_w);
        out.accepted_count = tau;
        out.correction_or_bonus_tok = sm_tok[tau];
        out.proposed_count = k_b;
        // NEVER substitute the bonus/unconditional target draw for a residual slot here:
        // flag `needs_fallback = 1` ONLY when no positive residual token existed anywhere!
        out.needs_fallback = (out.correction_or_bonus_tok < 0) ? 1 : 0;
        out.fork_sib_bonus_tok = sm_fork_tok;
        out.pad0 = 0;
    }
    if (lane <= kBvMaxK) {
        if (lane <= k_b) {
            out.w[lane] = r1.w[lane];
            out.log_w[lane] = r1.log_w[lane];
            out.residual_mass[lane] = sm_S[lane];
        } else {
            out.w[lane] = 0.0;
            out.log_w[lane] = -static_cast<double>(INFINITY);
            out.residual_mass[lane] = 0.0;
        }
    }
}

// ============================================================================
// Convenience Host Launch Wrappers (100% CUDA Graph Capturable)
// ============================================================================

inline void launch_sharded_logsumexp_and_tok(
    const float* d_logits_local,
    const int32_t* d_row_idx,
    const int32_t* d_tok_ids,
    const double* d_inv_temps,
    ShardLogSumExpTok* d_part,
    ShardLogSumExpTok* d_out,
    int N,
    int V_local,
    int vocab_off,
    cudaStream_t stream,
    int n_parts = kBvSplitParts
) {
    if (N <= 0 || V_local <= 0) return;
    if (n_parts < 1) n_parts = 1;
    if (n_parts > kBvSplitParts) n_parts = kBvSplitParts;
    rt_sharded_logsumexp_and_tok_part_kernel<<<dim3(n_parts, N), 256, 0, stream>>>(
        d_logits_local, nullptr, d_row_idx, nullptr, d_tok_ids, d_inv_temps, nullptr,
        d_part, N, V_local, vocab_off, n_parts);
    rt_sharded_logsumexp_and_tok_final_kernel<<<N, 1, 0, stream>>>(
        d_part, d_out, N, n_parts);
}

// Fused single-grid launcher computing target p `[0..N)` and draft q `[N..2N)` in 1 launch!
inline void launch_sharded_logsumexp_pair(
    const float* d_target_logits_local,
    const float* d_draft_logits_local,
    const int32_t* d_t_row_idx,
    const int32_t* d_d_row_idx,
    const int32_t* d_tok_ids,
    const double* d_inv_tp,
    const double* d_inv_tq,
    ShardLogSumExpTok* d_part,
    ShardLogSumExpTok* d_out,
    int N,
    int V_local,
    int vocab_off,
    cudaStream_t stream,
    int n_parts = 8
) {
    if (N <= 0 || V_local <= 0) return;
    if (n_parts < 1) n_parts = 1;
    if (n_parts > kBvSplitParts) n_parts = kBvSplitParts;
    rt_sharded_logsumexp_and_tok_part_kernel<<<dim3(n_parts, 2 * N), 256, 0, stream>>>(
        d_target_logits_local, d_draft_logits_local,
        d_t_row_idx, d_d_row_idx, d_tok_ids, d_inv_tp, d_inv_tq,
        d_part, N, V_local, vocab_off, n_parts);
    rt_sharded_logsumexp_and_tok_final_kernel<<<2 * N, 1, 0, stream>>>(
        d_part, d_out, 2 * N, n_parts);
}

inline void launch_sharded_residual_gumbel_argmax(
    const float* d_target_logits_local,
    const float* d_draft_logits_local,
    const int32_t* d_target_row_idx,
    const int32_t* d_draft_row_idx,
    const double* d_inv_tp,
    const double* d_inv_tq,
    const double* d_log_w,
    const double* d_log_z_p,
    const double* d_log_z_q,
    const uint64_t* d_seeds,
    const uint64_t* d_positions,
    ShardResidualCand* d_part,
    ShardResidualCand* d_out,
    int N,
    int V_local,
    int vocab_off,
    cudaStream_t stream,
    uint32_t bonus_domain = kDomainVerifyBonus,
    int n_parts = 8,
    const uint8_t* d_sam_kind = nullptr,
    const int32_t* d_sam_tok  = nullptr,
    const double* d_sam_alpha = nullptr,
    const uint32_t* d_item_bonus_domain = nullptr,
    const __nv_bfloat16* d_draft_base_b = nullptr,
    const __nv_bfloat16* d_draft_mk_m   = nullptr,
    ds41::propcal_p19c::PropCalMomentsShard* d_mom_part = nullptr,
    double* d_psam_part = nullptr,
    ds41::propcal_p19c::R2PiggybackPacket* d_piggy_out = nullptr
) {
    if (N <= 0 || V_local <= 0) return;
    if (n_parts < 1) n_parts = 1;
    if (n_parts > kBvSplitParts) n_parts = kBvSplitParts;
    rt_sharded_residual_gumbel_argmax_part_kernel<<<dim3(n_parts, N), 256, 0, stream>>>(
        d_target_logits_local, d_draft_logits_local,
        d_target_row_idx, d_draft_row_idx,
        d_inv_tp, d_inv_tq, d_log_w, d_log_z_p, d_log_z_q,
        d_seeds, d_positions, d_part,
        N, V_local, vocab_off, n_parts, bonus_domain,
        d_sam_kind, d_sam_tok, d_sam_alpha, d_item_bonus_domain,
        d_draft_base_b, d_draft_mk_m, d_mom_part, d_psam_part);
    rt_sharded_residual_gumbel_argmax_final_kernel<<<N, 1, 0, stream>>>(
        d_part, d_out, N, n_parts, d_mom_part, d_psam_part, d_piggy_out);
}

inline void launch_bv_merge4_lse_compute_w(
    const ShardLogSumExpTok* d_all_lse,
    const double* d_inv_tp,
    const double* d_inv_tq,
    const uint64_t* d_slot_seeds,
    const uint64_t* d_slot_base_pos,
    const int32_t* d_slot_k,
    const int32_t* d_slot_draft_off,
    const int32_t* d_slot_item_off,
    DeviceBlockVerifyR1Slot* d_r1_out,
    double* d_r2_log_w,
    double* d_r2_logz_p,
    double* d_r2_logz_q,
    int B,
    int K_uniform,
    int total_drafts,
    int world_size,
    cudaStream_t stream,
    const uint8_t* d_sam_kind = nullptr,
    const int32_t* d_sam_tok  = nullptr,
    const double* d_sam_alpha = nullptr,
    const int32_t* d_tok_ids  = nullptr
) {
    if (B <= 0 || total_drafts <= 0) return;
    bv_merge4_lse_compute_w_kernel<<<B, 32, 0, stream>>>(
        d_all_lse, d_inv_tp, d_inv_tq,
        d_slot_seeds, d_slot_base_pos,
        d_slot_k, d_slot_draft_off, d_slot_item_off,
        d_r1_out, d_r2_log_w, d_r2_logz_p, d_r2_logz_q,
        B, K_uniform, total_drafts, world_size,
        d_sam_kind, d_sam_tok, d_sam_alpha, d_tok_ids);
}

inline void launch_bv_merge4_choose_depth_and_token(
    const DeviceBlockVerifyR1Slot* d_r1_slots,
    const ShardResidualCand* d_all_res,
    const int32_t* d_slot_item_off,
    DeviceBlockVerifyResult* d_results,
    int B,
    int K_uniform,
    int total_block_items,
    int world_size,
    cudaStream_t stream,
    const int32_t* d_slot_fork_item_idx = nullptr
) {
    if (B <= 0 || total_block_items <= 0) return;
    bv_merge4_choose_depth_and_token_kernel<<<B, 32, 0, stream>>>(
        d_r1_slots, d_all_res, d_slot_item_off, d_results,
        B, K_uniform, total_block_items, world_size, d_slot_fork_item_idx);
}

// ============================================================================
// Pass 19D: Sparse-Support Sequential `OT-ForkVerify` GPU Kernels
//   (ZERO Round-3 RoCE Hops, Piggybacked +288 B onto Round-2 AllGather!)
// ============================================================================

__global__ void rt_sharded_sparse_fork_r2_part_kernel(
    const float* __restrict__ target_logits_local, // [*, V_local]
    const float* __restrict__ draft_logits_local,  // [*, V_local]
    int32_t target_row,
    int32_t draft_row,
    double inv_tp,
    double inv_tq,
    const double* __restrict__ d_log_w_ptr,        // [1] exact FP64 log_w[j*] (or nullptr => 0.0)
    const double* __restrict__ d_log_z_p_ptr,      // [1] exact FP64 logZ_p[j*]
    const double* __restrict__ d_log_z_q_ptr,      // [1] exact FP64 logZ_q[j*]
    const ds41::ot_fork::SparseForkSupport* __restrict__ d_sup,
    uint64_t step_seed,
    uint64_t pos_jstar,
    uint8_t sam_kind,
    int32_t sam_tok,
    double sam_alpha,
    ds41::ot_fork::ShardSparseForkR2Payload* __restrict__ d_part, // [n_parts]
    int V_local,
    int vocab_off,
    int n_parts
) {
    const int part = static_cast<int>(blockIdx.x);
    if (part >= n_parts) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ int32_t sm_tok_L[ds41::ot_fork::kSparseMaxL];
    __shared__ double  sm_r1_in[ds41::ot_fork::kSparseMaxL];
    __shared__ int32_t sm_num_L;
    __shared__ unsigned long long sm_cta_ord;

    if (tid == 0) {
        sm_num_L = (d_sup && d_sup->valid()) ? d_sup->num_L : 0;
        sm_cta_ord = bv_double_to_ordered_ull(-static_cast<double>(INFINITY));
    }
    if (tid < ds41::ot_fork::kSparseMaxL) {
        sm_tok_L[tid] = (d_sup != nullptr) ? d_sup->tok_L[tid] : -1;
        sm_r1_in[tid] = 0.0;
    }
    __syncthreads();

    const int32_t nL = sm_num_L;
    const double log_w  = d_log_w_ptr ? *d_log_w_ptr : 0.0;
    const double log_zp = d_log_z_p_ptr ? *d_log_z_p_ptr : 0.0;
    const double log_zq = d_log_z_q_ptr ? *d_log_z_q_ptr : 0.0;

    const float* p_ptr = target_logits_local + static_cast<size_t>(target_row) * static_cast<size_t>(V_local);
    const float* q_ptr = (draft_logits_local && draft_row >= 0)
        ? (draft_logits_local + static_cast<size_t>(draft_row) * static_cast<size_t>(V_local))
        : nullptr;

    const int chunk   = (V_local + n_parts - 1) / n_parts;
    const int v_start = part * chunk;
    const int v_end   = min(V_local, v_start + chunk);

    const bool is_pm  = (sam_kind == 2u);
    const bool is_mix = (sam_kind == 1u) && (sam_tok >= 0) &&
                        isfinite(sam_alpha) && (sam_alpha > 0.0) && (sam_alpha < 1.0);
    const double log_1ma = is_mix ? log1p(-sam_alpha) : 0.0;
    const double log_a   = is_mix ? log(sam_alpha) : -static_cast<double>(INFINITY);

    const bool valid_params =
        (nL > 0) && (target_logits_local != nullptr) &&
        (is_pm || (q_ptr != nullptr && isfinite(inv_tq) && inv_tq > 0.0 && isfinite(log_zq))) &&
        isfinite(log_w) && (log_w > -1e290) &&
        isfinite(inv_tp) && (inv_tp > 0.0) &&
        isfinite(log_zp);

    constexpr double kMaxGumbelUb = 37.0;
    constexpr double kInv2p52     = 1.0 / 4503599627370496.0;

    double  local_s_out = 0.0;
    double  best_s      = -1e300;
    int32_t best_id     = -1;

    if (valid_params) {
        for (int v = v_start + tid; v < v_end; v += 256) {
            const float lp_f = p_ptr[v];
            if (!isfinite(lp_f)) continue;
            const int32_t igid = vocab_off + v;

            const double a = log_w + static_cast<double>(lp_f) * inv_tp - log_zp;
            if (!isfinite(a) || !(a > -1e290)) continue;

            double r1_lin = 0.0;
            double log_r1 = -1e300;
            bool pos = false;
            if (is_pm) {
                if (igid == sam_tok) continue;
                log_r1 = a;
                r1_lin = (a > -745.0) ? exp(a) : 0.0;
                pos = true;
            } else {
                const float lq_f = q_ptr[v];
                const double b_d = isfinite(lq_f)
                    ? (static_cast<double>(lq_f) * inv_tq - log_zq)
                    : -static_cast<double>(INFINITY);
                double b = b_d;
                if (is_mix) {
                    const double td = (isfinite(b_d) && (b_d > -1e290))
                        ? (log_1ma + b_d) : -static_cast<double>(INFINITY);
                    b = (igid == sam_tok) ? ds41::stoch_sam::ssam_logaddexp(td, log_a) : td;
                }
                pos = compute_log_residual_exact(a, b, r1_lin, log_r1);
            }
            if (!pos) continue;

            int32_t idx_L = -1;
            for (int32_t i = 0; i < nL; ++i) {
                if (sm_tok_L[i] == igid) { idx_L = i; break; }
            }
            if (idx_L >= 0) {
                sm_r1_in[idx_L] = r1_lin;
                continue;
            }

            local_s_out += r1_lin;

            // Exact 64-bit FP64 CTA lower-bound pruning for outside-L Gumbel-max (kDomainSparseOutR)
            const double cur_lb = bv_ordered_ull_to_double(bv_ld_shared_relaxed_ull(&sm_cta_ord));
            if (log_r1 + kMaxGumbelUb < cur_lb) continue;

            const uint32_t gid = static_cast<uint32_t>(igid);
            const uint64_t bits52 = philox_verify_u64(
                step_seed, pos_jstar, gid, ds41::ot_fork::kDomainSparseOutR);
            const uint32_t hi24 = static_cast<uint32_t>(bits52 >> 28);
            if (hi24 < 0xFF0000u) {
                const float u_hi = static_cast<float>(hi24 + 1u) * (1.0f / 16777216.0f);
                const double g_ub = static_cast<double>(-__logf(-__logf(u_hi))) + 0.1;
                if (log_r1 + g_ub < cur_lb) continue;
            }
            const double u  = (static_cast<double>(bits52) + 0.5) * kInv2p52;
            const double sc = log_r1 + (-log(-log(u)));
            if (best_id < 0 || sc > best_s || (sc == best_s && igid < best_id)) {
                best_s  = sc;
                best_id = igid;
                if (sc > cur_lb) {
                    bv_atomic_max_shared_ull(&sm_cta_ord, bv_double_to_ordered_ull(sc));
                }
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_s_out += __shfl_xor_sync(0xFFFFFFFFu, local_s_out, off);
        const double  os  = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
        const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
        if (oid >= 0 && (best_id < 0 || os > best_s || (os == best_s && oid < best_id))) {
            best_s  = os;
            best_id = oid;
        }
    }

    __shared__ double  sm_sout[8];
    __shared__ double  sm_bs[8];
    __shared__ int32_t sm_bid[8];
    if (lane == 0) {
        sm_sout[warp] = local_s_out;
        sm_bs[warp]   = best_s;
        sm_bid[warp]  = best_id;
    }
    __syncthreads();

    if (tid == 0) {
        ds41::ot_fork::ShardSparseForkR2Payload out{};
        for (int32_t i = 0; i < nL; ++i) {
            out.r1_in[i] = sm_r1_in[i];
        }
        out.s_out = ((sm_sout[0] + sm_sout[1]) + (sm_sout[2] + sm_sout[3])) +
                    ((sm_sout[4] + sm_sout[5]) + (sm_sout[6] + sm_sout[7]));
        double  bs  = -1e300;
        int32_t bid = -1;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int32_t oid = sm_bid[w];
            if (oid >= 0 && (bid < 0 || sm_bs[w] > bs || (sm_bs[w] == bs && oid < bid))) {
                bs  = sm_bs[w];
                bid = oid;
            }
        }
        out.out_score = (bid >= 0) ? bs : -1e300;
        out.out_tok   = bid;
        out.valid     = valid_params ? 1 : 0;
        d_part[part]  = out;
    }
}

__global__ void rt_sharded_sparse_fork_r2_final_kernel(
    const ds41::ot_fork::ShardSparseForkR2Payload* __restrict__ d_part, // [n_parts]
    ds41::ot_fork::ShardSparseForkR2Payload* __restrict__ d_out,        // [1]
    int32_t num_L,
    int n_parts
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int np = (n_parts < 1) ? 1 : ((n_parts > kBvSplitParts) ? kBvSplitParts : n_parts);
    const int nL = (num_L < 0) ? 0 : ((num_L > ds41::ot_fork::kSparseMaxL) ? ds41::ot_fork::kSparseMaxL : num_L);

    double ms[kBvSplitParts];
    double  best_s  = -1e300;
    int32_t best_id = -1;
    int32_t all_v   = 1;

    ds41::ot_fork::ShardSparseForkR2Payload out{};
    for (int p = 0; p < np; ++p) {
        ms[p] = d_part[p].s_out;
        all_v &= (d_part[p].valid != 0) ? 1 : 0;
        for (int i = 0; i < nL; ++i) {
            out.r1_in[i] += d_part[p].r1_in[i];
        }
        const int32_t id = d_part[p].out_tok;
        if (id >= 0) {
            const double sc = d_part[p].out_score;
            if (best_id < 0 || sc > best_s || (sc == best_s && id < best_id)) {
                best_s  = sc;
                best_id = id;
            }
        }
    }

    int cur = np;
    while (cur > 1) {
        const int half = cur >> 1;
        for (int i = 0; i < half; ++i) {
            ms[i] = ms[2 * i] + ms[2 * i + 1];
        }
        if (cur & 1) {
            ms[half] = ms[cur - 1];
            cur = half + 1;
        } else {
            cur = half;
        }
    }

    out.s_out     = ms[0];
    out.out_score = (best_id >= 0) ? best_s : -1e300;
    out.out_tok   = best_id;
    out.valid     = all_v;
    *d_out        = out;
}

inline void launch_sharded_sparse_fork_r2(
    const float* d_target_logits_local,
    const float* d_draft_logits_local,
    int32_t target_row,
    int32_t draft_row,
    double inv_tp,
    double inv_tq,
    const double* d_log_w_ptr,
    const double* d_log_z_p_ptr,
    const double* d_log_z_q_ptr,
    const ds41::ot_fork::SparseForkSupport* d_sup,
    int32_t num_L,
    uint64_t step_seed,
    uint64_t pos_jstar,
    uint8_t sam_kind,
    int32_t sam_tok,
    double sam_alpha,
    ds41::ot_fork::ShardSparseForkR2Payload* d_part,
    ds41::ot_fork::ShardSparseForkR2Payload* d_out,
    int V_local,
    int vocab_off,
    cudaStream_t stream,
    int n_parts = 8
) {
    if (V_local <= 0 || num_L <= 0 || !d_sup || !d_part || !d_out) return;
    if (n_parts < 1) n_parts = 1;
    if (n_parts > kBvSplitParts) n_parts = kBvSplitParts;
    rt_sharded_sparse_fork_r2_part_kernel<<<n_parts, 256, 0, stream>>>(
        d_target_logits_local, d_draft_logits_local,
        target_row, draft_row, inv_tp, inv_tq,
        d_log_w_ptr, d_log_z_p_ptr, d_log_z_q_ptr,
        d_sup, step_seed, pos_jstar,
        sam_kind, sam_tok, sam_alpha,
        d_part, V_local, vocab_off, n_parts);
    rt_sharded_sparse_fork_r2_final_kernel<<<1, 1, 0, stream>>>(
        d_part, d_out, num_L, n_parts);
}

// GPU-resident Round-2 Sparse-Support Sequential OT-ForkVerify resolver (1 warp, < 2 us, ZERO Round-3!).
// Reads piggybacked `ShardSparseForkR2Payload` from the EXACT SAME Round-2 AllGather buffer `d_all_res`.
__global__ void bv_merge4_sparse_ot_fork_decision_kernel(
    const DeviceBlockVerifyResult* __restrict__ d_bv_results,   // [B], reads slot 0
    const ShardResidualCand* __restrict__ d_all_res,            // [W, r2_stride_cands]
    const ds41::ot_fork::SparseForkSupport* __restrict__ d_sup, // [1]
    ds41::ot_fork::SparseOtForkDecision* __restrict__ d_dec_out,// [1]
    uint64_t step_seed,
    uint64_t base_pos,
    int sib0_item_idx,
    int sib1_item_idx,
    int sparse_cand_offset, // offset (in ShardResidualCand units) of piggybacked ShardSparseForkR2Payload
    int r2_stride_cands,    // per-rank stride (in ShardResidualCand units) in d_all_res
    int world_size
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int W = (world_size < 1) ? 1 : ((world_size > ds41::kMaxWorldSize) ? ds41::kMaxWorldSize : world_size);

    int32_t sib_bon[ds41::ot_fork::kSparseMaxF] = {-1, -1};
    const int sib_idx[2] = {sib0_item_idx, sib1_item_idx};
    for (int f = 0; f < 2; ++f) {
        if (sib_idx[f] >= 0 && sib_idx[f] < sparse_cand_offset) {
            ShardResidualCand sh[ds41::kMaxWorldSize];
            for (int r = 0; r < W; ++r) {
                sh[r] = d_all_res[r * r2_stride_cands + sib_idx[f]];
            }
            merge_residual_shards(sh, W, nullptr, &sib_bon[f], nullptr);
        }
    }

    const ds41::ot_fork::SparseForkSupport sup = *d_sup;
    ds41::ot_fork::ShardSparseForkR2Payload sf_sh[ds41::kMaxWorldSize];
    for (int r = 0; r < W; ++r) {
        const ShardResidualCand* p_c = d_all_res + static_cast<size_t>(r) * r2_stride_cands + sparse_cand_offset;
        sf_sh[r] = *reinterpret_cast<const ds41::ot_fork::ShardSparseForkR2Payload*>(p_c);
    }
    const ds41::ot_fork::MergedSparseForkR2State merged =
        ds41::ot_fork::merge_sparse_fork_r2_shards(sf_sh, W, sup.num_L);

    const DeviceBlockVerifyResult& bv0 = d_bv_results[0];
    *d_dec_out = ds41::ot_fork::resolve_sparse_ot_fork_r2_f64(
        bv0.accepted_count,
        bv0.correction_or_bonus_tok,
        sib_bon,
        sup,
        merged,
        step_seed,
        base_pos);
}

inline void launch_bv_merge4_sparse_ot_fork_decision(
    const DeviceBlockVerifyResult* d_bv_results,
    const ShardResidualCand* d_all_res,
    const ds41::ot_fork::SparseForkSupport* d_sup,
    ds41::ot_fork::SparseOtForkDecision* d_dec_out,
    uint64_t step_seed,
    uint64_t base_pos,
    int sib0_item_idx,
    int sib1_item_idx,
    int sparse_cand_offset,
    int r2_stride_cands,
    int world_size,
    cudaStream_t stream
) {
    if (!d_bv_results || !d_all_res || !d_sup || !d_dec_out) return;
    bv_merge4_sparse_ot_fork_decision_kernel<<<1, 32, 0, stream>>>(
        d_bv_results, d_all_res, d_sup, d_dec_out,
        step_seed, base_pos, sib0_item_idx, sib1_item_idx,
        sparse_cand_offset, r2_stride_cands, world_size);
}

} // namespace bverify
} // namespace ds41
