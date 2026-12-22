// src/runtime/16_lm_head.cuh — Row-sharded LM head, Philox Gumbel-Max, and certified INT8 head kernels
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/16_lm_head.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// 8. Row-Sharded LM Head + Exact Local Philox4x32 Gumbel-Max Argmax
// ============================================================================
template <bool HasGrammarMask = false>
__global__ void rt_lm_head_local_argmax_kernel(
    const float* __restrict__ local_logits, // [M_chunk, V_local]
    const uint64_t* __restrict__ seeds,     // [M_chunk]
    const uint64_t* __restrict__ seq_pos,   // [M_chunk]
    const float* __restrict__ temps,        // [M_chunk]
    double* __restrict__ out_best_score,    // [M_chunk]
    int32_t* __restrict__ out_best_id,      // [M_chunk]
    int M_chunk, int V_local, int vocab_offset,
    const uint32_t* __restrict__ grammar_masks = nullptr,      // [M_chunk, grammar_vocab_words]
    const uint8_t* __restrict__ grammar_row_active = nullptr,  // [M_chunk]
    int grammar_vocab_words = 0
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M_chunk) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const float* row = local_logits + static_cast<size_t>(m) * V_local;
    const float temp = temps ? temps[m] : 0.0f;
    const bool greedy = (!isfinite(temp) || temp <= 0.0f);
    const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(temp));
    const uint64_t seed = seeds ? seeds[m] : 0ULL;
    const uint64_t pos  = seq_pos ? seq_pos[m] : 0ULL;
    const uint32_t* row_mask = nullptr;
    uint32_t mask_words = 0u;
    if constexpr (HasGrammarMask) {
        if (grammar_masks && grammar_row_active && grammar_vocab_words > 0 && grammar_row_active[m] != 0u) {
            row_mask = grammar_masks + static_cast<size_t>(m) * static_cast<size_t>(grammar_vocab_words);
            mask_words = static_cast<uint32_t>(grammar_vocab_words);
        }
    }

    __shared__ int sm_cta_ord;
    if (tid == 0) sm_cta_ord = dev_float_to_ordered_int(-3.4e38f);
    __syncthreads();

    double best_s = -1e300;
    int32_t best_id = vocab_offset;
    bool bad = false; // any NaN/Inf logit in this row (numerical quarantine)
    if (greedy) {
        for (int v = tid; v < V_local; v += blockDim.x) {
            float lv = row[v];
            bad |= !isfinite(lv);
            int32_t gid = vocab_offset + v;
            if constexpr (HasGrammarMask) {
                if (row_mask != nullptr) {
                    const uint32_t u = static_cast<uint32_t>(gid);
                    const uint32_t w = u >> 5;
                    if (gid < 0 || w >= mask_words || (((row_mask[w] >> (u & 31u)) & 1u) == 0u)) {
                        continue;
                    }
                }
            }
            double l = isfinite(lv) ? static_cast<double>(lv) : -1e300;
            if (l > best_s || (l == best_s && gid < best_id)) {
                best_s = l;
                best_id = gid;
            }
        }
    } else {
        const float inv_t_f = static_cast<float>(inv_t);
        for (int v0 = 0; v0 < V_local; v0 += static_cast<int>(blockDim.x)) {
            const int v = v0 + tid;
            bool active = (v < V_local);
            const float lv = active ? row[v] : 0.0f;
            bad |= (active && !isfinite(lv));
            const int32_t gid = vocab_offset + v;
            if constexpr (HasGrammarMask) {
                if (active && row_mask != nullptr) {
                    const uint32_t u = static_cast<uint32_t>(gid);
                    const uint32_t w = u >> 5;
                    active = (gid >= 0 && w < mask_words && (((row_mask[w] >> (u & 31u)) & 1u) != 0u));
                }
            }
            dev_philox_gumbel_f64_update_warp_pruned(
                active, seed, pos, static_cast<uint32_t>(gid),
                lv, inv_t, inv_t_f, 1.0, 1.0f,
                &sm_cta_ord, best_s, best_id);
        }
    }
    if (bad) best_s = ds41::numeric_guard::fault_score(); // wins every max reduction below

    __shared__ double sm_s[256];
    __shared__ int32_t sm_id[256];
    sm_s[tid] = best_s;
    sm_id[tid] = best_id;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            if (sm_s[tid + st] > sm_s[tid] ||
                (sm_s[tid + st] == sm_s[tid] && sm_id[tid + st] < sm_id[tid])) {
                sm_s[tid] = sm_s[tid + st];
                sm_id[tid] = sm_id[tid + st];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_best_score[m] = sm_s[0];
        out_best_id[m] = sm_id[0];
        if constexpr (HasGrammarMask) {
            // On a TP4 vocab shard where all local tokens are masked out, `sm_s[0]` stays -1e300
            // without indicating a numerical fault; another rank's allowed token wins the allreduce.
            const bool row_bad = (row_mask != nullptr)
                ? (sm_s[0] >= 1e300 || isnan(sm_s[0]))
                : ds41::numeric_guard::score_faulted(sm_s[0]);
            if (row_bad) ds41::router_guard::report_head(m);
        } else {
            if (ds41::numeric_guard::score_faulted(sm_s[0])) ds41::router_guard::report_head(m);
        }
    }
}

// Pass 16J Target 2: Pack local argmax (score, id) into 16B DistributedArgmaxCandidate
// and reduce 4-rank Direct-MR Ring AllGather right inside Segment-C CUDA Graph (0-ULP exact!).
template <bool USE_PDL = false>
__global__ void rt_lm_head_pack_arg_cands_kernel(
    const double* __restrict__ scores,
    const int32_t* __restrict__ ids,
    DistributedArgmaxCandidate* __restrict__ out_cands,
    int M,
    const uint32_t* __restrict__ slot_fault = nullptr,         // prompt path: state-fault word of the slot
    uint32_t slot_cleared = 0u,                                // which counts if it is newer than this
    const uint32_t* __restrict__ slot_fault_arr = nullptr,     // prestaged/graph path: [kMaxSlots] fault seqs
    const uint32_t* __restrict__ slot_fault_pos_arr = nullptr, // prestaged/graph path: [kMaxSlots] min fault pos
    const uint32_t* __restrict__ slot_cleared_arr = nullptr,   // prestaged/graph path: [kMaxSlots] cleared seqs
    const int32_t*  __restrict__ batch_slots = nullptr,        // prestaged/graph path: [M] slot IDs
    const int32_t*  __restrict__ batch_positions = nullptr     // prestaged/graph path: [M] positions
) {
    ds41::prim::pdl_wait<USE_PDL>();
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m < M) {
        bool bad = (slot_fault != nullptr && *slot_fault > slot_cleared);
        if (!bad && slot_fault_arr != nullptr && slot_cleared_arr != nullptr && batch_slots != nullptr) {
            const int s = batch_slots[m];
            if (s >= 0 && s < kMaxSlots && slot_fault_arr[s] > slot_cleared_arr[s]) {
                const int32_t p = (batch_positions != nullptr) ? batch_positions[m] : -1;
                bad = (slot_fault_pos_arr == nullptr) || (p < 0) ||
                      (slot_fault_pos_arr[s] <= static_cast<uint32_t>(p));
            }
        }
        out_cands[m].score    = bad
            ? ds41::numeric_guard::fault_score() : scores[m];
        out_cands[m].token_id = ids[m];
        out_cands[m].pad      = 0;
    }
    ds41::prim::pdl_launch_dependents<USE_PDL>();
}

// Block/token verification samples from d_logits_local_ without a Gumbel score, so it needs its
// own row check: out_fault[m] = 1 when the final hidden state of row m has NaN/Inf (or is zero).
__global__ void rt_row_fault_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    uint32_t* __restrict__ out_fault,    // host-mapped [M]
    int M, int K
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const __nv_bfloat16* row = X + static_cast<size_t>(m) * K;
    float amax = 0.0f;
    bool bad = false;
    for (int k = tid; k < K; k += static_cast<int>(blockDim.x)) {
        const float v = __bfloat162float(row[k]);
        bad |= !isfinite(v);
        amax = fmaxf(amax, fabsf(v));
    }
    const int any_bad = __syncthreads_or(bad ? 1 : 0);
    const int any_nonzero = __syncthreads_or(amax > 0.0f ? 1 : 0);
    if (tid == 0) out_fault[m] = (any_bad != 0 || any_nonzero == 0) ? 1u : 0u;
}

// Prompt-logprobs logit check: out_fault[m] = 1 when any FP32 local logit in row m is NaN/Inf.
__global__ void rt_logits_nonfinite_kernel(
    const float* __restrict__ logits, // [M, V]
    uint32_t* __restrict__ out_fault, // host-mapped [M]
    int M, int V
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
    bool bad = false;
    for (int v = tid; v < V; v += static_cast<int>(blockDim.x)) {
        bad |= !isfinite(row[v]);
    }
    const int any_bad = __syncthreads_or(bad ? 1 : 0);
    if (tid == 0) out_fault[m] = (any_bad != 0) ? 1u : 0u;
}

// ORs non-finite target logit detection into out_fault[0..M-1] across each rank's vocab shard.
__global__ void rt_logits_fault_or_kernel(
    const float* __restrict__ logits,    // [M, V_local]
    uint32_t* __restrict__ out_fault,    // host-mapped [M]
    int M, int V_local
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V_local);
    bool bad = false;
    for (int v = tid; v < V_local; v += static_cast<int>(blockDim.x)) {
        bad |= !isfinite(row[v]);
    }
    if (__syncthreads_or(bad ? 1 : 0) != 0 && tid == 0) {
        out_fault[m] = 1u;
    }
}

// ORs non-finite draft logit detection for neural draft depths (row_mask bit j == 1) into out_fault[dst_row_off + j].
__global__ void rt_logits_fault_or_slot_kernel(
    const float* __restrict__ logits,    // [*, V_local]
    uint32_t* __restrict__ out_fault,    // host-mapped [max_M]
    int src_row_off,
    int dst_row_off,
    int K,
    uint32_t row_mask,
    int V_local
) {
    const int j = static_cast<int>(blockIdx.x);
    if (j >= K || ((row_mask >> j) & 1u) == 0u) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const float* row = logits + static_cast<size_t>(src_row_off + j) * static_cast<size_t>(V_local);
    bool bad = false;
    for (int v = tid; v < V_local; v += static_cast<int>(blockDim.x)) {
        bad |= !isfinite(row[v]);
    }
    if (__syncthreads_or(bad ? 1 : 0) != 0 && tid == 0) {
        out_fault[dst_row_off + j] = 1u;
    }
}

// `W` ranks. Three ranks never write row 3, so reading it would let a zero beat negative scores.
template <int W = 4>
__global__ void rt_lm_head_reduce4_argmax_kernel(
    const DistributedArgmaxCandidate* __restrict__ gathered_4xM,
    DistributedArgmaxCandidate* __restrict__ out_cands,
    int M
) {
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M) return;
    DistributedArgmaxCandidate best = gathered_4xM[m];
    #pragma unroll
    for (int r = 1; r < W; ++r) {
        const DistributedArgmaxCandidate cand = gathered_4xM[static_cast<size_t>(r) * M + m];
        if (cand.score > best.score || (cand.score == best.score && cand.token_id < best.token_id)) {
            best = cand;
        }
    }
    best.pad = 0;
    out_cands[m] = best;
}

// Pass 16J Target 1: Publish step-j DSpark draft tokens directly to mapped host mailbox
// inside the captured DSpark CUDA Graph so Grace-CPU Engram L1 io_uring prefetch overlaps
// draft_{j+1}..draft_{K-1} + L0 (~0.5 us/step, 100% CUDA Graph capturable, 0-ULP!).
__global__ void rt_dspark_publish_step_toks_host_kernel(
    const void* __restrict__ step_out,
    bool is_top8,
    int pack_offset,
    int bc,
    int j,
    ds41::engram_dpf::DsparkStreamMailbox* __restrict__ mb
) {
    if (blockIdx.x != 0 || !mb || !step_out) return;
    const int tid = static_cast<int>(threadIdx.x);
    for (int bi = tid; bi < bc; bi += static_cast<int>(blockDim.x)) {
        int32_t tok = 0;
        int32_t alt1 = -1;
        int32_t alt2 = -1;
        if (is_top8) {
            const auto* t8 = static_cast<const ds41::gumbel_top8::DsparkTop8Out*>(step_out);
            tok  = t8[pack_offset + bi].primary_id;
            alt1 = t8[pack_offset + bi].fork_alt_id;
            alt2 = t8[pack_offset + bi].fork2_alt_id;
        } else {
            const auto* dp = static_cast<const dspark_int8::DsparkStepOut*>(step_out);
            tok = dp[pack_offset + bi].token_id;
        }
        mb->tokens[j * bc + bi]      = tok;
        mb->alt_tokens[j * bc + bi]  = alt1;
        mb->alt2_tokens[j * bc + bi] = alt2;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t val = static_cast<uint32_t>(j + 1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&mb->published_steps), "r"(val) : "memory");
#else
        atomicExch_system(&mb->published_steps, val);
#endif
    }
}

// ============================================================================
// 8b. Per-Row INT8 Certified 0-ULP Exact LM Head (M <= 16 Decode -> ~0.75 ms!)
// ============================================================================
// Matches `pack/export_aux_tables_1214.py` (`DS41CI8H` v1) & `kernels/ds41_cert_int8_lmhead.cu`:
//   Pass 1: Coalesced uint2/uint4 INT8 streaming GEMV (L2::evict_first, 1 read of W_int8 for all M<=16!)
//           computes exact FP64 lower/upper bounds (including Philox4x32 Gumbel-Max noise)
//           and updates global max lower bound `best_lb[m]` via ordered-u64 FP64 atomicMax.
//   Pass 2: Fast filter `ub[m, v] >= best_lb[m]` appends exact surviving row indices (~1-5 rows!).
//   Pass 3: Exact BF16 dot-product rescore of every survivor against `head.weight` -> 0-ULP exact!

__device__ __forceinline__ unsigned long long dev_f64_to_ordered_u64(double x) {
    unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(x));
    return (bits & 0x8000000000000000ULL) ? (~bits) : (bits ^ 0x8000000000000000ULL);
}

__device__ __forceinline__ double dev_ordered_u64_to_f64(unsigned long long o) {
    unsigned long long bits = (o & 0x8000000000000000ULL) ? (o ^ 0x8000000000000000ULL) : (~o);
    return __longlong_as_double(static_cast<long long>(bits));
}

// Build certified per-row INT8 table on GPU directly from BF16 head.weight (matches export_aux_tables_1214.py!)
__global__ void rt_cert_int8_build_kernel(
    const __nv_bfloat16* __restrict__ head_bf16, // [V_local, K]
    int8_t* __restrict__ w_int8,                 // [V_local, K]
    float* __restrict__ row_scale,               // [V_local]
    float* __restrict__ row_wnorm,               // [V_local]
    float* __restrict__ row_bound,               // [V_local]
    int V_local, int K
) {
    const int v = static_cast<int>(blockIdx.x);
    if (v >= V_local) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const __nv_bfloat16* row = head_bf16 + static_cast<size_t>(v) * K;

    float local_amax = 0.0f;
    double local_wn2 = 0.0;
    uint32_t local_nf = 0u;
    for (int k = tid; k < K; k += 256) {
        float val = __bfloat162float(row[k]);
        if (!isfinite(val)) {
            local_nf = 1u;
        } else {
            local_amax = fmaxf(local_amax, fabsf(val));
            local_wn2 += static_cast<double>(val) * static_cast<double>(val);
        }
    }

    __shared__ float sm_max[256];
    __shared__ double sm_sum[256];
    __shared__ uint32_t sm_nf[256];
    sm_max[tid] = local_amax;
    sm_sum[tid] = local_wn2;
    sm_nf[tid]  = local_nf;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sm_max[tid] = fmaxf(sm_max[tid], sm_max[tid + st]);
            sm_sum[tid] += sm_sum[tid + st];
            sm_nf[tid]  |= sm_nf[tid + st];
        }
        __syncthreads();
    }

    const bool row_nonfinite = (sm_nf[0] != 0u);
    const float amax = sm_max[0];
    const float sc = (!row_nonfinite && amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const double w_norm = sqrt(sm_sum[0]);

    int8_t* dst = w_int8 + static_cast<size_t>(v) * K;
    double local_res2 = 0.0;
    for (int k = tid; k < K; k += 256) {
        float val = __bfloat162float(row[k]);
        if (row_nonfinite || !isfinite(val)) {
            dst[k] = 0;
        } else {
            float qf = fminf(127.0f, fmaxf(-127.0f, val * inv_sc));
            int qi = __float2int_rn(qf);
            dst[k] = static_cast<int8_t>(qi);
            float deq = static_cast<float>(qi) * sc;
            double diff = static_cast<double>(val) - static_cast<double>(deq);
            local_res2 += diff * diff;
        }
    }
    sm_sum[tid] = local_res2;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm_sum[tid] += sm_sum[tid + st];
        __syncthreads();
    }

    if (tid == 0) {
        if (row_nonfinite) {
            row_scale[v] = 0.0f;
            row_wnorm[v] = CUDART_INF_F;
            row_bound[v] = CUDART_INF_F;
        } else {
            const double res_norm = sqrt(sm_sum[0]);
            const float wn_f32 = nextafterf(static_cast<float>(w_norm), CUDART_INF_F);
            const double bnd = res_norm * 1.001 + 6.5e-4 * w_norm + 1e-35;
            const float bd_f32 = nextafterf(static_cast<float>(bnd), CUDART_INF_F);
            row_scale[v] = sc;
            row_wnorm[v] = wn_f32;
            row_bound[v] = bd_f32;
        }
    }
}

// Compute exact outward-rounded ||x[m]||_2 and initialize best_lb / seed_v / n_surv for M <= 16 rows
template <bool USE_PDL = false>
__global__ void rt_cert_int8_xnorm_init_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M, K]
    float* __restrict__ x_norms,               // [M]
    unsigned long long* __restrict__ best_lb,  // [M]
    unsigned long long* __restrict__ seed_v,   // [M]
    int32_t* __restrict__ n_surv,              // [M]
    int M, int K
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) {
        ds41::prim::pdl_wait<USE_PDL>();
        ds41::prim::pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    ds41::prim::pdl_wait<USE_PDL>();
    const __nv_bfloat16* row = X + static_cast<size_t>(m) * K;
    double sum2 = 0.0;
    for (int k = tid; k < K; k += 256) {
        double v = static_cast<double>(__bfloat162float(row[k]));
        sum2 += v * v;
    }
    __shared__ double sm[256];
    sm[tid] = sum2;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        x_norms[m] = nextafterf(static_cast<float>(sqrt(sm[0])), CUDART_INF_F);
        best_lb[m] = dev_f64_to_ordered_u64(-1e300);
        seed_v[m]  = 0ULL;
        n_surv[m]  = 0;
        if (m == 0) {
            if (M < 2) n_surv[1] = 0;
            if (M < 3) n_surv[2] = 0;
        }
    }
    ds41::prim::pdl_launch_dependents<USE_PDL>();
}

// Pass 1: Coalesced Streaming INT8 Certified GEMV (8 warps = 8 rows/CTA, reads W_int8 ONCE for all M <= M_MAX!)
// Pass 9C: Also tracks top-1 coarse candidate `seed_v[m]` so a 1.5 us exact 1-row seed rescore tightens
// `best_lb[m]` from `max - err` to `max` (cutting the survivor window in half: 2*err -> 1*err, 0-ULP exact!).
template <int M_MAX>
__global__ void rt_cert_int8_pass1_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M, K=5120]
    const int8_t* __restrict__ W_int8,         // [V_local, K=5120]
    const float* __restrict__ row_scale,       // [V_local]
    const float* __restrict__ row_bound,       // [V_local]
    const float* __restrict__ x_norms,         // [M]
    const uint64_t* __restrict__ seeds,        // [M]
    const uint64_t* __restrict__ seq_pos,      // [M]
    const float* __restrict__ temps,           // [M]
    double* __restrict__ coarse_ub,            // [M, V_local]
    unsigned long long* __restrict__ best_lb,  // [M]
    unsigned long long* __restrict__ seed_v,   // [M]
    int M, int V_local, int K, int vocab_offset
) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int v       = static_cast<int>(blockIdx.x) * 8 + warp_id;

    __shared__ double sm_lb[8][M_MAX];
    __shared__ unsigned long long sm_sv[8][M_MAX];
    __shared__ float  sm_acc[8][M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (lane == 0) {
            sm_lb[warp_id][m] = -1e300;
            sm_sv[warp_id][m] = 0ULL;
        }
    }

    if (v < V_local) {
        const uint64_t evict_pol = dev_evict_first_pol();
        const uint2* w_u2 = reinterpret_cast<const uint2*>(W_int8 + static_cast<size_t>(v) * K);
        float acc[M_MAX];
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

        const int n_steps = K >> 8; // K / 256 (20 steps for K = 5120)
        for (int s = 0; s < n_steps; ++s) {
            const int u2_idx = s * 32 + lane;
            uint2 wv = dev_ld_u2_pol(w_u2 + u2_idx, evict_pol);
            float wf[8];
            wf[0] = static_cast<float>(static_cast<int8_t>(wv.x & 0xFFu));
            wf[1] = static_cast<float>(static_cast<int8_t>((wv.x >> 8) & 0xFFu));
            wf[2] = static_cast<float>(static_cast<int8_t>((wv.x >> 16) & 0xFFu));
            wf[3] = static_cast<float>(static_cast<int8_t>((wv.x >> 24) & 0xFFu));
            wf[4] = static_cast<float>(static_cast<int8_t>(wv.y & 0xFFu));
            wf[5] = static_cast<float>(static_cast<int8_t>((wv.y >> 8) & 0xFFu));
            wf[6] = static_cast<float>(static_cast<int8_t>((wv.y >> 16) & 0xFFu));
            wf[7] = static_cast<float>(static_cast<int8_t>((wv.y >> 24) & 0xFFu));

            const int col8 = u2_idx; // index in units of 8 BF16 (= 16 bytes = uint4)
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < M) {
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K) + col8);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 f0 = __bfloat1622float2(x2[0]);
                    float2 f1 = __bfloat1622float2(x2[1]);
                    float2 f2 = __bfloat1622float2(x2[2]);
                    float2 f3 = __bfloat1622float2(x2[3]);
                    float dot = fmaf(wf[0], f0.x, fmaf(wf[1], f0.y,
                                fmaf(wf[2], f1.x, fmaf(wf[3], f1.y,
                                fmaf(wf[4], f2.x, fmaf(wf[5], f2.y,
                                fmaf(wf[6], f3.x, wf[7] * f3.y)))))));
                    acc[m] += dot;
                }
            }
        }

        // Warp-reduce each acc[m]
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], off);
                }
            }
        }

        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < M) sm_acc[warp_id][m] = acc[m];
            }
        }
        __syncwarp();
        // Evaluate all M <= 16 rows in PARALLEL across lanes 0..M-1 (up to 16x faster FP64 Gumbel at T=1.0!)
        if (lane < M) {
            const int m = lane;
            const double sc = static_cast<double>(__ldg(row_scale + v));
            const double bd = static_cast<double>(__ldg(row_bound + v));
            const uint32_t gid = static_cast<uint32_t>(vocab_offset + v);
            const double yhat = static_cast<double>(sm_acc[warp_id][m]) * sc;
            const double err = bd * static_cast<double>(__ldg(x_norms + m));
            const float temp = temps ? __ldg(temps + m) : 0.0f;
            const bool greedy = (!isfinite(temp) || temp <= 0.0f);
            const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(temp));
            const double g = greedy ? 0.0 : dev_philox_gumbel_f64(
                seeds ? __ldg(seeds + m) : 0ULL,
                seq_pos ? __ldg(seq_pos + m) : 0ULL, gid);
            const bool ov_risk = (!isfinite(yhat)) || (!isfinite(err)) || (err >= 2.0e35) ||
                                 (!isfinite(static_cast<float>(yhat + err))) ||
                                 (!isfinite(static_cast<float>(yhat - err)));
            const double lb = ov_risk ? -1e300 : ((yhat - err) * inv_t + g);
            const double ub = ov_risk ? ds41::numeric_guard::fault_score() : ((yhat + err) * inv_t + g);
            coarse_ub[static_cast<size_t>(m) * V_local + v] = ub;
            sm_lb[warp_id][m] = lb;
            if (!ov_risk) {
                const float mid_f = static_cast<float>(yhat * inv_t + g);
                const uint32_t ord_u32 = static_cast<uint32_t>(dev_float_to_ordered_int(mid_f)) ^ 0x80000000u;
                sm_sv[warp_id][m] = (static_cast<unsigned long long>(ord_u32) << 32) | static_cast<unsigned int>(v);
            }
        }
    }

    __syncthreads();
    if (static_cast<int>(threadIdx.x) < M) {
        const int m = static_cast<int>(threadIdx.x);
        double blk_lb = sm_lb[0][m];
        unsigned long long blk_sv = sm_sv[0][m];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            blk_lb = fmax(blk_lb, sm_lb[w][m]);
            if (sm_sv[w][m] > blk_sv) blk_sv = sm_sv[w][m];
        }
        if (blk_lb > -1e299) {
            atomicMax(best_lb + m, dev_f64_to_ordered_u64(blk_lb));
        }
        if (blk_sv > 0ULL) {
            atomicMax(seed_v + m, blk_sv);
        }
    }
}

// Pass 1b (Pass 9C / 15M): 1-warp/row exact BF16 MMA seed rescore of `seed_v[m]` (~1.5 us total!).
// Uses exact `mma.sync.aligned.m16n8k16` sequential K-order -> 0-ULP bit-identical to M=1..1024 BF16 MMA LM head!
__global__ void rt_cert_int8_seed_rescore_kernel(
    const __nv_bfloat16* __restrict__ X,          // [M, K]
    const __nv_bfloat16* __restrict__ head_bf16,  // [V_local, K]
    const unsigned long long* __restrict__ seed_v,// [M]
    const uint64_t* __restrict__ seeds,           // [M]
    const uint64_t* __restrict__ seq_pos,         // [M]
    const float* __restrict__ temps,              // [M]
    unsigned long long* __restrict__ best_lb,     // [M]
    int M, int V_local, int K, int vocab_offset
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int lane = static_cast<int>(threadIdx.x); // 32 threads = 1 warp
    const unsigned long long sv = seed_v[m];
    if (sv == 0ULL) return;
    const int v = static_cast<int>(sv & 0xFFFFFFFFu);
    if (v < 0 || v >= V_local) return;

    __shared__ __align__(16) uint4 sm_w[32];
    float d0 = 0.0f, d2 = 0.0f;
    ds41::cert_p17c::cuda::p17c_mma_bf16_exact_row_mlp4(
        X + static_cast<size_t>(m) * K,
        head_bf16 + static_cast<size_t>(v) * K,
        sm_w, 1, K, 1u, d0, d2);
    (void)d2;
    if (lane == 0 && isfinite(d0)) {
        const float temp = temps ? temps[m] : 0.0f;
        const bool greedy = (!isfinite(temp) || temp <= 0.0f);
        const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(temp));
        const double l = static_cast<double>(d0);
        const uint32_t gid = static_cast<uint32_t>(vocab_offset + v);
        const double exact_sc = greedy
            ? l
            : fma(l, inv_t, dev_philox_gumbel_f64(seeds ? seeds[m] : 0ULL, seq_pos ? seq_pos[m] : 0ULL, gid));
        atomicMax(best_lb + m, dev_f64_to_ordered_u64(exact_sc));
    }
}

// Pass 2 (Pass 9C): Warp-Ballot Union-Mask Filter across ALL M <= 16 rows in ONE 1D pass!
// Stores deduplicated `(surv_ids[k], surv_masks[k])` so each surviving `head_bf16[v]` is read AT MOST ONCE!
__global__ void rt_cert_int8_filter_kernel(
    const double* __restrict__ coarse_ub,          // [M, V_local]
    const unsigned long long* __restrict__ best_lb,// [M]
    int32_t* __restrict__ surv_ids,                // [V_local]
    int32_t* __restrict__ surv_masks,              // [V_local]
    int32_t* __restrict__ n_surv,                  // [1] union survivor count
    int M, int V_local
) {
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const int v   = static_cast<int>(blockIdx.x) * 256 + tid;
    __shared__ double sm_thr[16];
    if (tid < M) {
        sm_thr[tid] = dev_ordered_u64_to_f64(best_lb[tid]);
    }
    __syncthreads();

    uint32_t mask = 0u;
    if (v < V_local) {
        for (int m = 0; m < M; ++m) {
            if (!(coarse_ub[static_cast<size_t>(m) * V_local + v] < sm_thr[m])) {
                mask |= (1u << m);
            }
        }
    }
    const unsigned active = __ballot_sync(0xFFFFFFFFu, mask != 0u);
    if (active != 0u) {
        const int lane = tid & 31;
        const int first_lane = __ffs(static_cast<int>(active)) - 1;
        int base_idx = 0;
        if (lane == first_lane) {
            base_idx = atomicAdd(n_surv, __popc(active));
        }
        base_idx = __shfl_sync(0xFFFFFFFFu, base_idx, first_lane);
        if (mask != 0u) {
            const int rank_in_warp = __popc(active & ((1u << lane) - 1u));
            const int idx = base_idx + rank_in_warp;
            surv_ids[idx]   = v;
            surv_masks[idx] = static_cast<int32_t>(mask);
        }
    }
}

// Pass 3a (Pass 9C): Deduplicated Multi-Row Union BF16 Rescore (reads each surviving `head_bf16[v]` ONCE!)
// Uses L2::evict_first on `head_bf16` + exact Y-first FMA pair order -> 0-ULP bit-exact to full BF16 GEMV!
template <bool USE_PDL = false>
__global__ void rt_cert_int8_rescore_part_kernel(
    const __nv_bfloat16* __restrict__ X,          // [M, K]
    const __nv_bfloat16* __restrict__ head_bf16,  // [V_local, K]
    const int32_t* __restrict__ surv_ids,         // [V_local]
    const int32_t* __restrict__ surv_masks,       // [V_local]
    const int32_t* __restrict__ n_surv,           // [1]
    const uint64_t* __restrict__ seeds,           // [M]
    const uint64_t* __restrict__ seq_pos,         // [M]
    const float* __restrict__ temps,              // [M]
    double* __restrict__ part_score,              // [M, num_part_ctas]
    int32_t* __restrict__ part_id,                // [M, num_part_ctas]
    int M, int V_local, int K, int vocab_offset, int num_part_ctas, int surv_cap
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= num_part_ctas) {
        ds41::prim::pdl_wait<USE_PDL>();
        ds41::prim::pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x); // 256 threads = 8 warps
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    __shared__ double   sm_s[8][16];
    __shared__ int32_t  sm_id[8][16];
    __shared__ double   sm_inv_t[16];
    __shared__ uint64_t sm_seed[16];
    __shared__ uint64_t sm_pos[16];
    __shared__ uint8_t  sm_greedy[16];

    if (lane < M) {
        sm_s[warp_id][lane]  = -1e300;
        sm_id[warp_id][lane] = vocab_offset;
    }
    if (tid < M) {
        const float temp = temps ? temps[tid] : 0.0f;
        const bool gr = (!isfinite(temp) || temp <= 0.0f);
        sm_greedy[tid] = gr ? 1u : 0u;
        sm_inv_t[tid]  = gr ? 1.0 : (1.0 / static_cast<double>(temp));
        sm_seed[tid]   = seeds ? seeds[tid] : 0ULL;
        sm_pos[tid]    = seq_pos ? seq_pos[tid] : 0ULL;
    }
    // Overlap immutable temps/seeds/seq_pos setup & FP64 reciprocal before waiting on filter writes!
    ds41::prim::pdl_wait<USE_PDL>();
    __syncthreads();

    const int ns = n_surv[0];
    const bool use_surv = (ns > 0 && ns <= surv_cap);
    const int total_cand = use_surv ? ns : V_local;
    const uint32_t full_mask = (M >= 32) ? 0xFFFFFFFFu : ((1u << M) - 1u);

    __shared__ __align__(16) uint4 sm_w[8][32];
    const int g = lane >> 2; // 0..7 (handles rows g and g+8!)
    const int t = lane & 3;  // 0..3
    const int global_warp = b * 8 + warp_id;
    const int stride_warps = num_part_ctas * 8;

    auto update_row_lane = [&](int m, float val, int32_t gid) {
        if (!isfinite(val)) {
            sm_s[warp_id][m]  = ds41::numeric_guard::fault_score();
            sm_id[warp_id][m] = gid;
            return;
        }
        const double l = static_cast<double>(val);
        const double sc = sm_greedy[m]
            ? l
            : fma(l, sm_inv_t[m], dev_philox_gumbel_f64(sm_seed[m], sm_pos[m], static_cast<uint32_t>(gid)));
        if (sc > sm_s[warp_id][m] || (sc == sm_s[warp_id][m] && gid < sm_id[warp_id][m])) {
            sm_s[warp_id][m]  = sc;
            sm_id[warp_id][m] = gid;
        }
    };

    for (int s = global_warp; s < total_cand; s += stride_warps) {
        const int v = use_surv ? surv_ids[s] : s;
        const uint32_t mask = use_surv ? static_cast<uint32_t>(surv_masks[s]) : full_mask;
        const int32_t gid = vocab_offset + v;
        float d0 = 0.0f, d2 = 0.0f;
        ds41::cert_p17c::cuda::p17c_mma_bf16_exact_row_mlp4(
            X, head_bf16 + static_cast<size_t>(v) * K, sm_w[warp_id], M, K, mask, d0, d2);
        if (t == 0) {
            if ((g < M) && ((mask & (1u << g)) != 0u))         update_row_lane(g,     d0, gid);
            if ((g + 8 < M) && ((mask & (1u << (g + 8))) != 0u)) update_row_lane(g + 8, d2, gid);
        }
    }

    __syncthreads();
    if (tid < M) {
        double bs = sm_s[0][tid];
        int32_t bid = sm_id[0][tid];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_s[w][tid] > bs || (sm_s[w][tid] == bs && sm_id[w][tid] < bid)) {
                bs = sm_s[w][tid];
                bid = sm_id[w][tid];
            }
        }
        part_score[static_cast<size_t>(tid) * num_part_ctas + b] = bs;
        part_id[static_cast<size_t>(tid) * num_part_ctas + b] = bid;
    }
    ds41::prim::pdl_launch_dependents<USE_PDL>();
}

// Pass 3b: Final 1-warp reduction across `num_part_ctas` partial winners
template <bool USE_PDL = false>
__global__ void rt_cert_int8_rescore_final_kernel(
    const double* __restrict__ part_score,   // [M, num_part_ctas]
    const int32_t* __restrict__ part_id,     // [M, num_part_ctas]
    double* __restrict__ out_best_score,     // [M]
    int32_t* __restrict__ out_best_id,       // [M]
    int M, int num_part_ctas, int vocab_offset,
    const float* __restrict__ x_norms        // [M] ||x|| from rt_cert_int8_xnorm_init_kernel
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) {
        ds41::prim::pdl_wait<USE_PDL>();
        ds41::prim::pdl_launch_dependents<USE_PDL>();
        return;
    }
    ds41::prim::pdl_wait<USE_PDL>();
    const int lane = static_cast<int>(threadIdx.x); // 32 threads
    double bs = -1e300;
    int32_t bid = vocab_offset;
    for (int i = lane; i < num_part_ctas; i += 32) {
        double s = part_score[static_cast<size_t>(m) * num_part_ctas + i];
        int32_t id = part_id[static_cast<size_t>(m) * num_part_ctas + i];
        if (s > bs || (s == bs && id < bid)) {
            bs = s;
            bid = id;
        }
    }
    __shared__ double sm_s[32];
    __shared__ int32_t sm_id[32];
    sm_s[lane] = bs;
    sm_id[lane] = bid;
    __syncthreads();
    for (int st = 16; st > 0; st >>= 1) {
        if (lane < st) {
            if (sm_s[lane + st] > sm_s[lane] ||
                (sm_s[lane + st] == sm_s[lane] && sm_id[lane + st] < sm_id[lane])) {
                sm_s[lane] = sm_s[lane + st];
                sm_id[lane] = sm_id[lane + st];
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
        // The certificate bounds assume a finite ||x|| and finite rescored logits.
        const bool ok = ds41::numeric_guard::row_norm_ok(x_norms[m]) &&
                        !ds41::numeric_guard::score_faulted(sm_s[0]);
        out_best_score[m] = ok ? sm_s[0] : ds41::numeric_guard::fault_score();
        if (!ok) ds41::router_guard::report_head(m);
        out_best_id[m] = sm_id[0];
    }
    ds41::prim::pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// Pass 15S Wave 1: Wide Certified INT8 LM Head for M in (16, 64] (`C8 / C16`!)
//   - Pass 1a: Reuses Blackwell Tensor-Core `dspark_int8::launch_dspark_int8_head`
//     (reads 165.5 MB `W_int8` ONCE at 220 GB/s = ~0.74 ms vs 331 MB BF16!)
//   - Pass 1b: Warp-pruned FP32->FP64 outward-rounded bounds + ordered-u64 `best_lb`
//     (prunes >99% of FP64 `log()` calls -> ~0.10 ms for all M <= 64 rows!)
//   - Pass 2/3: 64-bit union survivor bitmask + exact `mma.sync.aligned.m16n8k16`
//     sequential K-order rescore -> 100% 0-ULP BIT-EXACT!
// ============================================================================
__global__ void rt_cert_int8_bounds_from_yhat_kernel(
    const float* __restrict__ yhat_all,        // [M, V_local] FP32 from Blackwell INT8 TC head
    const float* __restrict__ row_bound,       // [V_local]
    const float* __restrict__ x_norms,         // [M]
    const uint64_t* __restrict__ seeds,        // [M]
    const uint64_t* __restrict__ seq_pos,      // [M]
    const float* __restrict__ temps,           // [M]
    float* __restrict__ coarse_ub_f32,         // [M, V_local] outward-rounded (+inf) FP32 upper bound
    unsigned long long* __restrict__ best_lb,  // [M]
    unsigned long long* __restrict__ seed_v,   // [M]
    int M, int V_local, int vocab_offset
) {
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const int v0_base = static_cast<int>(blockIdx.x) * 256;

    const float xn_f = __ldg(x_norms + m);
    const double xn  = static_cast<double>(xn_f);
    const float temp = temps ? __ldg(temps + m) : 0.0f;
    const bool greedy = (!isfinite(temp) || temp <= 0.0f);
    const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(temp));
    const uint64_t seed = seeds ? __ldg(seeds + m) : 0ULL;
    const uint64_t pos  = seq_pos ? __ldg(seq_pos + m) : 0ULL;

    const float* yhat_row = yhat_all + static_cast<size_t>(m) * V_local;
    float* ub_row         = coarse_ub_f32 + static_cast<size_t>(m) * V_local;

    __shared__ double             sm_lb[256];
    __shared__ unsigned long long sm_sv[256];
    __shared__ float              sm_cur_lb_f;
    if (tid == 0) {
        const double cur_g = dev_ordered_u64_to_f64(best_lb[m]);
        sm_cur_lb_f = (cur_g > -1e299) ? __double2float_rd(cur_g) : -3.4e38f;
    }
    __syncthreads();

    double my_lb = -1e300;
    unsigned long long my_sv = 0ULL;
    const int stride = static_cast<int>(gridDim.x) * 256;

    for (int v = v0_base + tid; v < V_local; v += stride) {
        const float yf = yhat_row[v];
        const float bf = __ldg(row_bound + v);
        const double yhat = static_cast<double>(yf);
        const double err  = static_cast<double>(bf) * xn;
        if (!isfinite(yf) || !isfinite(err) || err >= 2.0e35 ||
            !isfinite(static_cast<float>(yhat + err)) ||
            !isfinite(static_cast<float>(yhat - err))) {
            ub_row[v] = CUDART_INF_F;
            continue;
        }
        if (greedy) {
            const double lb = yhat - err;
            const double ub = yhat + err;
            ub_row[v] = __double2float_ru(ub);
            if (lb > my_lb) my_lb = lb;
            const float mid_f = yf;
            const uint32_t ord_u32 = static_cast<uint32_t>(dev_float_to_ordered_int(mid_f)) ^ 0x80000000u;
            const unsigned long long sv = (static_cast<unsigned long long>(ord_u32) << 32) | static_cast<unsigned int>(v);
            if (sv > my_sv) my_sv = sv;
        } else {
            // Fast Philox4x32 + FP32 Gumbel upper bound skips >99% of FP64 log() calls while remaining 100% sound!
            const uint32_t gid = static_cast<uint32_t>(vocab_offset + v);
            uint32_t k0 = static_cast<uint32_t>(seed);
            uint32_t k1 = static_cast<uint32_t>(seed >> 32);
            uint32_t c0 = gid;
            uint32_t c1 = static_cast<uint32_t>(pos);
            uint32_t c2 = static_cast<uint32_t>(pos >> 32);
            uint32_t c3 = 0x44533431u;
            #pragma unroll
            for (int r = 0; r < 10; ++r) {
                const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
                const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
                const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
                const uint32_t lo0 = static_cast<uint32_t>(p0);
                const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
                const uint32_t lo1 = static_cast<uint32_t>(p1);
                c0 = hi1 ^ c1 ^ k0;
                c1 = lo1;
                c2 = hi0 ^ c3 ^ k1;
                c3 = lo0;
                k0 += 0x9E3779B9u;
                k1 += 0xBB67AE85u;
            }
            const uint64_t bits52 = ((static_cast<uint64_t>(c0) << 20) ^ (c1 & 0xFFFFFu)) & ((1ULL << 52) - 1ULL);
            const uint32_t hi24 = static_cast<uint32_t>(bits52 >> 28);

            const float hi_term = __double2float_ru((yhat + err) * inv_t);
            const float cur_lb_f = fmaxf(sm_cur_lb_f, (my_lb > -1e299) ? __double2float_rd(my_lb) : -3.4e38f);
            bool fast_pruned = false;
            if (hi24 < 0xFF0000u) {
                const float u_hi = static_cast<float>(hi24 + 1u) * (1.0f / 16777216.0f);
                const float g_ub_f = -__logf(-__logf(u_hi)) + 0.05f;
                const float ub_fast = hi_term + g_ub_f + 1e-4f * (fabsf(hi_term) + fabsf(g_ub_f)) + 0.05f;
                if (ub_fast < cur_lb_f) {
                    ub_row[v] = ub_fast;
                    fast_pruned = true;
                }
            }
            if (!fast_pruned) {
                constexpr double kInv2p52 = 1.0 / 4503599627370496.0;
                const double u = (static_cast<double>(bits52) + 0.5) * kInv2p52;
                const double g = -log(-log(u));
                const double lb = fma(yhat - err, inv_t, g);
                const double ub = fma(yhat + err, inv_t, g);
                ub_row[v] = __double2float_ru(ub);
                if (lb > my_lb) {
                    my_lb = lb;
                }
                const float mid_f = static_cast<float>(fma(yhat, inv_t, g));
                const uint32_t ord_u32 = static_cast<uint32_t>(dev_float_to_ordered_int(mid_f)) ^ 0x80000000u;
                const unsigned long long sv = (static_cast<unsigned long long>(ord_u32) << 32) | static_cast<unsigned int>(v);
                if (sv > my_sv) my_sv = sv;
            }
        }
    }

    sm_lb[tid] = my_lb;
    sm_sv[tid] = my_sv;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sm_lb[tid] = fmax(sm_lb[tid], sm_lb[tid + st]);
            if (sm_sv[tid + st] > sm_sv[tid]) sm_sv[tid] = sm_sv[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (sm_lb[0] > -1e299) {
            atomicMax(best_lb + m, dev_f64_to_ordered_u64(sm_lb[0]));
        }
        if (sm_sv[0] > 0ULL) {
            atomicMax(seed_v + m, sm_sv[0]);
        }
    }
}

// Pass 17C: `rt_cert_int8_filter_wide_kernel` replaced by fixed-capacity `p17c_cert_filter_f32_wide_kernel`.

__global__ void rt_cert_int8_rescore_part_wide_kernel(
    const __nv_bfloat16* __restrict__ X,          // [M, K]
    const __nv_bfloat16* __restrict__ head_bf16,  // [V_local, K]
    const int32_t* __restrict__ surv_ids,         // [V_local]
    const uint64_t* __restrict__ surv_masks,      // [V_local]
    const int32_t* __restrict__ n_surv,           // [1]
    const uint64_t* __restrict__ seeds,           // [M]
    const uint64_t* __restrict__ seq_pos,         // [M]
    const float* __restrict__ temps,              // [M]
    double* __restrict__ part_score,              // [M, num_part_ctas]
    int32_t* __restrict__ part_id,                // [M, num_part_ctas]
    int M, int V_local, int K, int vocab_offset, int num_part_ctas, int surv_cap
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= num_part_ctas) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads = 8 warps
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    __shared__ double   sm_s[8][64];
    __shared__ int32_t  sm_id[8][64];
    __shared__ double   sm_inv_t[64];
    __shared__ uint64_t sm_seed[64];
    __shared__ uint64_t sm_pos[64];
    __shared__ uint8_t  sm_greedy[64];

    for (int m = lane; m < M; m += 32) {
        sm_s[warp_id][m]  = -1e300;
        sm_id[warp_id][m] = vocab_offset;
    }
    if (tid < M) {
        const float temp = temps ? temps[tid] : 0.0f;
        const bool gr = (!isfinite(temp) || temp <= 0.0f);
        sm_greedy[tid] = gr ? 1u : 0u;
        sm_inv_t[tid]  = gr ? 1.0 : (1.0 / static_cast<double>(temp));
        sm_seed[tid]   = seeds ? seeds[tid] : 0ULL;
        sm_pos[tid]    = seq_pos ? seq_pos[tid] : 0ULL;
    }
    __syncthreads();

    const int ns = n_surv[0];
    const bool use_surv = (ns > 0 && ns <= surv_cap);
    const int total_cand = use_surv ? ns : V_local;
    const uint64_t full_mask = (M >= 64) ? ~0ULL : ((1ULL << M) - 1ULL);

    const int k16_total = K >> 4;
    const int g = lane >> 2; // 0..7 (handles rows mg*16 + g and mg*16 + g + 8!)
    const int t = lane & 3;  // 0..3
    const int n_g16 = (M + 15) >> 4;
    const int global_warp  = b * 8 + warp_id;
    const int stride_warps = num_part_ctas * 8;

    auto update_row_lane = [&](int m, float val, int32_t gid) {
        if (!isfinite(val)) {
            sm_s[warp_id][m]  = ds41::numeric_guard::fault_score();
            sm_id[warp_id][m] = gid;
            return;
        }
        const double l = static_cast<double>(val);
        const double sc = sm_greedy[m]
            ? l
            : fma(l, sm_inv_t[m], dev_philox_gumbel_f64(sm_seed[m], sm_pos[m], static_cast<uint32_t>(gid)));
        if (sc > sm_s[warp_id][m] || (sc == sm_s[warp_id][m] && gid < sm_id[warp_id][m])) {
            sm_s[warp_id][m]  = sc;
            sm_id[warp_id][m] = gid;
        }
    };

    for (int s = global_warp; s < total_cand; s += stride_warps) {
        const int v = use_surv ? surv_ids[s] : s;
        const uint64_t mask = use_surv ? surv_masks[s] : full_mask;
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(head_bf16 + static_cast<size_t>(v) * K);
        const int32_t gid = vocab_offset + v;

        for (int mg = 0; mg < n_g16; ++mg) {
            const uint32_t sub_mask = static_cast<uint32_t>((mask >> (mg * 16)) & 0xFFFFu);
            if (sub_mask == 0u) continue;
            const int r0 = mg * 16 + g;
            const int r1 = r0 + 8;
            const bool need_r0 = (r0 < M) && ((sub_mask & (1u << g)) != 0u);
            const bool need_r1 = (r1 < M) && ((sub_mask & (1u << (g + 8))) != 0u);
            const uint32_t* x_r0_u32 = need_r0 ? reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r0) * K) : nullptr;
            const uint32_t* x_r1_u32 = need_r1 ? reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r1) * K) : nullptr;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int k16 = 0; k16 < k16_total; ++k16) {
                const int off0 = k16 * 8 + t;
                const int off1 = off0 + 4;
                const uint32_t a0 = need_r0 ? __ldg(x_r0_u32 + off0) : 0u;
                const uint32_t a2 = need_r0 ? __ldg(x_r0_u32 + off1) : 0u;
                const uint32_t a1 = need_r1 ? __ldg(x_r1_u32 + off0) : 0u;
                const uint32_t a3 = need_r1 ? __ldg(x_r1_u32 + off1) : 0u;
                const uint32_t b0 = (g == 0) ? __ldg(w_u32 + off0) : 0u;
                const uint32_t b1 = (g == 0) ? __ldg(w_u32 + off1) : 0u;
                dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if (t == 0) {
                if (need_r0) update_row_lane(r0, d0, gid);
                if (need_r1) update_row_lane(r1, d2, gid);
            }
        }
    }

    __syncthreads();
    if (tid < M) {
        double bs = sm_s[0][tid];
        int32_t bid = sm_id[0][tid];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_s[w][tid] > bs || (sm_s[w][tid] == bs && sm_id[w][tid] < bid)) {
                bs = sm_s[w][tid];
                bid = sm_id[w][tid];
            }
        }
        part_score[static_cast<size_t>(tid) * num_part_ctas + b] = bs;
        part_id[static_cast<size_t>(tid) * num_part_ctas + b] = bid;
    }
}

// Exact 0-ULP BF16 MMA survivor rescore for M in (64, 96] using 128-bit survivor masks.
__global__ void rt_cert_int8_rescore_part_m96_kernel(
    const __nv_bfloat16* __restrict__ X,          // [M, K]
    const __nv_bfloat16* __restrict__ head_bf16,  // [V_local, K]
    const int32_t* __restrict__ surv_ids,         // [surv_cap]
    const uint64_t* __restrict__ surv_masks_2,    // [surv_cap * 2]
    const int32_t* __restrict__ n_surv,           // [1]
    const uint64_t* __restrict__ seeds,           // [M]
    const uint64_t* __restrict__ seq_pos,         // [M]
    const float* __restrict__ temps,              // [M]
    double* __restrict__ part_score,              // [M, num_part_ctas]
    int32_t* __restrict__ part_id,                // [M, num_part_ctas]
    int M, int V_local, int K, int vocab_offset, int num_part_ctas, int surv_cap
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= num_part_ctas) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads = 8 warps
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    __shared__ double   sm_s[8][96];
    __shared__ int32_t  sm_id[8][96];
    __shared__ double   sm_inv_t[96];
    __shared__ uint64_t sm_seed[96];
    __shared__ uint64_t sm_pos[96];
    __shared__ uint8_t  sm_greedy[96];

    for (int m = lane; m < M; m += 32) {
        sm_s[warp_id][m]  = -1e300;
        sm_id[warp_id][m] = vocab_offset;
    }
    if (tid < M) {
        const float temp = temps ? temps[tid] : 0.0f;
        const bool gr = (!isfinite(temp) || temp <= 0.0f);
        sm_greedy[tid] = gr ? 1u : 0u;
        sm_inv_t[tid]  = gr ? 1.0 : (1.0 / static_cast<double>(temp));
        sm_seed[tid]   = seeds ? seeds[tid] : 0ULL;
        sm_pos[tid]    = seq_pos ? seq_pos[tid] : 0ULL;
    }
    __syncthreads();

    const int ns = n_surv[0];
    const bool use_surv = (ns > 0 && ns <= surv_cap);
    const int total_cand = use_surv ? ns : V_local;
    const uint64_t full_lo = (M >= 64) ? ~0ULL : ((1ULL << M) - 1ULL);
    const uint64_t full_hi = (M <= 64) ? 0ULL : ((M >= 128) ? ~0ULL : ((1ULL << (M - 64)) - 1ULL));

    const int k16_total = K >> 4;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_g16 = (M + 15) >> 4;
    const int global_warp  = b * 8 + warp_id;
    const int stride_warps = num_part_ctas * 8;

    auto update_row_lane = [&](int m, float val, int32_t gid) {
        if (!isfinite(val)) {
            sm_s[warp_id][m]  = ds41::numeric_guard::fault_score();
            sm_id[warp_id][m] = gid;
            return;
        }
        const double l = static_cast<double>(val);
        const double sc = sm_greedy[m]
            ? l
            : fma(l, sm_inv_t[m], dev_philox_gumbel_f64(sm_seed[m], sm_pos[m], static_cast<uint32_t>(gid)));
        if (sc > sm_s[warp_id][m] || (sc == sm_s[warp_id][m] && gid < sm_id[warp_id][m])) {
            sm_s[warp_id][m]  = sc;
            sm_id[warp_id][m] = gid;
        }
    };

    for (int s = global_warp; s < total_cand; s += stride_warps) {
        const int v = use_surv ? surv_ids[s] : s;
        const uint64_t mask_lo = use_surv ? surv_masks_2[static_cast<size_t>(s) * 2u + 0u] : full_lo;
        const uint64_t mask_hi = use_surv ? surv_masks_2[static_cast<size_t>(s) * 2u + 1u] : full_hi;
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(head_bf16 + static_cast<size_t>(v) * K);
        const int32_t gid = vocab_offset + v;

        for (int mg = 0; mg < n_g16; ++mg) {
            const uint64_t mword = (mg < 4) ? mask_lo : mask_hi;
            const uint32_t sub_mask = static_cast<uint32_t>((mword >> ((mg & 3) * 16)) & 0xFFFFu);
            if (sub_mask == 0u) continue;
            const int r0 = mg * 16 + g;
            const int r1 = r0 + 8;
            const bool need_r0 = (r0 < M) && ((sub_mask & (1u << g)) != 0u);
            const bool need_r1 = (r1 < M) && ((sub_mask & (1u << (g + 8))) != 0u);
            const uint32_t* x_r0_u32 = need_r0 ? reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r0) * K) : nullptr;
            const uint32_t* x_r1_u32 = need_r1 ? reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r1) * K) : nullptr;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int k16 = 0; k16 < k16_total; ++k16) {
                const int off0 = k16 * 8 + t;
                const int off1 = off0 + 4;
                const uint32_t a0 = need_r0 ? __ldg(x_r0_u32 + off0) : 0u;
                const uint32_t a2 = need_r0 ? __ldg(x_r0_u32 + off1) : 0u;
                const uint32_t a1 = need_r1 ? __ldg(x_r1_u32 + off0) : 0u;
                const uint32_t a3 = need_r1 ? __ldg(x_r1_u32 + off1) : 0u;
                const uint32_t b0 = (g == 0) ? __ldg(w_u32 + off0) : 0u;
                const uint32_t b1 = (g == 0) ? __ldg(w_u32 + off1) : 0u;
                dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if (t == 0) {
                if (need_r0) update_row_lane(r0, d0, gid);
                if (need_r1) update_row_lane(r1, d2, gid);
            }
        }
    }

    __syncthreads();
    if (tid < M) {
        double bs = sm_s[0][tid];
        int32_t bid = sm_id[0][tid];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_s[w][tid] > bs || (sm_s[w][tid] == bs && sm_id[w][tid] < bid)) {
                bs = sm_s[w][tid];
                bid = sm_id[w][tid];
            }
        }
        part_score[static_cast<size_t>(tid) * num_part_ctas + b] = bs;
        part_id[static_cast<size_t>(tid) * num_part_ctas + b] = bid;
    }
}

// Unified launcher for Certified INT8 LM Head (`M <= 64`, 100% 0-ULP exact, CUDA-Graph safe).
// Pass 17C:
//   - Stage 17C-1 (default): Fused TC-INT8 `m16n8k16` + Exact Integer-Philox LUT (`M <= 16`)
//     and Zero-FP64 Integer-Philox LUT bounds (`M in (16, 64]`).
//   - Stage 17C-2 (`ch.split_nibble == true`): 2-Plane Split-Nibble (`hi4` 82.7 MB Pass 1 +
//     optional `lo4` Stage-2 TC refine -> exact BF16 MMA rescore), 0 B extra RAM!
inline cudaError_t launch_rt_cert_int8_lmhead_pass1(
    const __nv_bfloat16* d_x_norm,
    const CertInt8HeadView& ch,
    float* d_cert_x_norms,
    const uint64_t* d_sample_seeds,
    const uint64_t* d_sample_pos,
    const float* d_sample_temps,
    double* d_cert_coarse,
    unsigned long long* d_cert_best_lb,
    unsigned long long* d_cert_seed_v,
    int32_t* d_cert_n_surv,
    int M, int V_local, int K, int vocab_off,
    cudaStream_t stream,
    bool force_legacy = false,
    bool split_use_lo4_refine = true,
    bool use_wide_fused = false,
    int* out_pass1_variant = nullptr,
    bool use_lmhead_pdl = ds41::pdl_epilogue::env_lmhead_pdl_enabled()
) {
    if (out_pass1_variant) *out_pass1_variant = -1;
    if (M == 0) return cudaSuccess;
    if (M < 0 || M > ds41::conc_unify::kCertInt8ExtMaxM || V_local <= 0 || K <= 0) {
        return cudaErrorInvalidValue;
    }
    const bool use_pdl = ds41::pdl_epilogue::lmhead_pdl_enabled_for_m(M, use_lmhead_pdl);
    if (use_pdl) {
        const cudaError_t st = ds41::pdl_epilogue::launch_pdl_kernel<true>(
            dim3(M), dim3(256), 0, stream, rt_cert_int8_xnorm_init_kernel<true>,
            d_x_norm, d_cert_x_norms, d_cert_best_lb, d_cert_seed_v, d_cert_n_surv, M, K);
        if (st != cudaSuccess) return st;
    } else {
        rt_cert_int8_xnorm_init_kernel<false><<<M, 256, 0, stream>>>(
            d_x_norm, d_cert_x_norms, d_cert_best_lb, d_cert_seed_v, d_cert_n_surv, M, K);
    }
    const bool use_p17c = (!force_legacy) && env_cert_p17c_enabled();
    if (M <= 16) {
        ds41::cert_p17c::cuda::DecoupledHi4Plane hi4_dec{};
        const bool use_decoupled_hi4 =
            (!ch.split_nibble) && use_p17c && ((K & 63) == 0) &&
            env_cert_hi4_low_m() && (M >= 1 && M <= env_cert_hi4_low_m_max_m()) &&
            ds41::cert_p17c::cuda::lookup_decoupled_hi4_plane(ch.w_int8, V_local, K, hi4_dec);
        if (ch.split_nibble && ((K & 63) == 0)) {
            if (out_pass1_variant) *out_pass1_variant = 6;
            const int gx64 = (V_local + 63) / 64;
            float* d_dot_hi4 = reinterpret_cast<float*>(d_cert_coarse);
            float* d_ub_f32  = split_use_lo4_refine
                ? (d_dot_hi4 + static_cast<size_t>(M) * static_cast<size_t>(V_local))
                : d_dot_hi4;
            if (split_use_lo4_refine) {
                ds41::cert_p17c::cuda::p17c_cert_split_hi4_m16_pass1_kernel<true><<<gx64, 256, 0, stream>>>(
                    d_x_norm, ch.hi4_plane(), ch.row_scale, ch.row_bound_hi4(), d_cert_x_norms,
                    d_sample_seeds, d_sample_pos, d_sample_temps,
                    d_dot_hi4, d_ub_f32, d_cert_best_lb, d_cert_seed_v, M, V_local, K, vocab_off);
            } else {
                ds41::cert_p17c::cuda::p17c_cert_split_hi4_m16_pass1_kernel<false><<<gx64, 256, 0, stream>>>(
                    d_x_norm, ch.hi4_plane(), ch.row_scale, ch.row_bound_hi4(), d_cert_x_norms,
                    d_sample_seeds, d_sample_pos, d_sample_temps,
                    nullptr, d_ub_f32, d_cert_best_lb, d_cert_seed_v, M, V_local, K, vocab_off);
            }
        } else if (use_decoupled_hi4) {
            if (out_pass1_variant) *out_pass1_variant = 6;
            // Pass 27C: Decoupled low-M hi4 plane (`82.7 MB`) — keeps flat INT8 intact for Pass 25A M32!
            const int gx64 = (V_local + 63) / 64;
            float* d_ub_f32 = reinterpret_cast<float*>(d_cert_coarse);
            ds41::cert_p17c::cuda::p17c_cert_split_hi4_m16_pass1_kernel<false><<<gx64, 256, 0, stream>>>(
                d_x_norm, hi4_dec.hi4_plane, ch.row_scale, hi4_dec.row_bound_hi4, d_cert_x_norms,
                d_sample_seeds, d_sample_pos, d_sample_temps,
                nullptr, d_ub_f32, d_cert_best_lb, d_cert_seed_v, M, V_local, K, vocab_off);
        } else if (use_p17c && ((K & 63) == 0)) {
            if (M <= 8) {
                if (out_pass1_variant) *out_pass1_variant = 0;
                // GB10 optimal for M <= 8: 225 GB/s MLP=2 uint4 GEMV (0.736-0.753 ms) + 14-26 us Int-Philox LUT!
                float* d_yhat_f32 = reinterpret_cast<float*>(d_cert_coarse);
                float* d_ub_f32   = d_yhat_f32 + static_cast<size_t>(M) * static_cast<size_t>(V_local);
                if (!dspark_int8::launch_dspark_int8_head(
                        d_x_norm, ch.w_int8, ch.row_scale, d_yhat_f32, M, V_local, K, stream)) {
                    const cudaError_t last = cudaPeekAtLastError();
                    return (last != cudaSuccess) ? last : cudaErrorInvalidConfiguration;
                }
                const int gx = std::min(16, std::max(1, (V_local + 255) / 256));
                if (use_pdl) {
                    const cudaError_t st = ds41::pdl_epilogue::launch_pdl_kernel<true>(
                        dim3(gx, M), dim3(256), 0, stream,
                        ds41::cert_p17c::cuda::p17c_cert_int8_bounds_from_yhat_kernel<true>,
                        d_yhat_f32, ch.row_bound, d_cert_x_norms,
                        d_sample_seeds, d_sample_pos, d_sample_temps,
                        d_ub_f32, d_cert_best_lb, d_cert_seed_v, M, V_local, vocab_off);
                    if (st != cudaSuccess) return st;
                } else {
                    ds41::cert_p17c::cuda::p17c_cert_int8_bounds_from_yhat_kernel<false><<<dim3(gx, M), 256, 0, stream>>>(
                        d_yhat_f32, ch.row_bound, d_cert_x_norms,
                        d_sample_seeds, d_sample_pos, d_sample_temps,
                        d_ub_f32, d_cert_best_lb, d_cert_seed_v, M, V_local, vocab_off);
                }
            } else {
                if (out_pass1_variant) *out_pass1_variant = 1;
                // GB10 optimal for M = 9..16: Fused TC-INT8 m16n8k16 + Integer-Philox LUT (0.807-0.812 ms)!
                const int gx64 = (V_local + 63) / 64;
                float* d_ub_f32 = reinterpret_cast<float*>(d_cert_coarse);
                if (use_pdl) {
                    const cudaError_t st = ds41::pdl_epilogue::launch_pdl_kernel<true>(
                        dim3(gx64), dim3(256), 0, stream,
                        ds41::cert_p17c::cuda::p17c_cert_int8_m16_fused_pass1_kernel<true>,
                        d_x_norm, ch.w_int8, ch.row_scale, ch.row_bound, d_cert_x_norms,
                        d_sample_seeds, d_sample_pos, d_sample_temps,
                        d_ub_f32, d_cert_best_lb, d_cert_seed_v, M, V_local, K, vocab_off);
                    if (st != cudaSuccess) return st;
                } else {
                    ds41::cert_p17c::cuda::p17c_cert_int8_m16_fused_pass1_kernel<false><<<gx64, 256, 0, stream>>>(
                        d_x_norm, ch.w_int8, ch.row_scale, ch.row_bound, d_cert_x_norms,
                        d_sample_seeds, d_sample_pos, d_sample_temps,
                        d_ub_f32, d_cert_best_lb, d_cert_seed_v, M, V_local, K, vocab_off);
                }
            }
        } else {
            if (out_pass1_variant) *out_pass1_variant = 0;
            const int n_blk = (V_local + 7) / 8;
            if (M == 1) {
                rt_cert_int8_pass1_kernel<1><<<n_blk, 256, 0, stream>>>(
                    d_x_norm, ch.w_int8, ch.row_scale, ch.row_bound, d_cert_x_norms,
                    d_sample_seeds, d_sample_pos, d_sample_temps,
                    d_cert_coarse, d_cert_best_lb, d_cert_seed_v, M, V_local, K, vocab_off);
            } else if (M <= 6) {
                rt_cert_int8_pass1_kernel<6><<<n_blk, 256, 0, stream>>>(
                    d_x_norm, ch.w_int8, ch.row_scale, ch.row_bound, d_cert_x_norms,
                    d_sample_seeds, d_sample_pos, d_sample_temps,
                    d_cert_coarse, d_cert_best_lb, d_cert_seed_v, M, V_local, K, vocab_off);
            } else if (M <= 8) {
                rt_cert_int8_pass1_kernel<8><<<n_blk, 256, 0, stream>>>(
                    d_x_norm, ch.w_int8, ch.row_scale, ch.row_bound, d_cert_x_norms,
                    d_sample_seeds, d_sample_pos, d_sample_temps,
                    d_cert_coarse, d_cert_best_lb, d_cert_seed_v, M, V_local, K, vocab_off);
            } else {
                rt_cert_int8_pass1_kernel<16><<<n_blk, 256, 0, stream>>>(
                    d_x_norm, ch.w_int8, ch.row_scale, ch.row_bound, d_cert_x_norms,
                    d_sample_seeds, d_sample_pos, d_sample_temps,
                    d_cert_coarse, d_cert_best_lb, d_cert_seed_v, M, V_local, K, vocab_off);
            }
        }
    } else if (M <= 32 && !ch.split_nibble && use_p17c && ((K & 63) == 0)) {
        if (out_pass1_variant) *out_pass1_variant = 2;
        // Pass 25A: Fused TC-INT8 M32 + Integer-Philox LUT Pass 1 (C8 M=20, C16 M=32)!
        // Eliminates the 8.2 MB yhat_f32 DRAM round-trip + second kernel launch (0-ULP exact).
        const int gx64 = (V_local + 63) / 64;
        float* d_ub_f32 = reinterpret_cast<float*>(d_cert_coarse);
        ds41::cert_p17c::cuda::p17c_cert_int8_m32_fused_pass1_kernel<<<gx64, 256, 0, stream>>>(
            d_x_norm, ch.w_int8, ch.row_scale, ch.row_bound, d_cert_x_norms,
            d_sample_seeds, d_sample_pos, d_sample_temps,
            d_ub_f32, d_cert_best_lb, d_cert_seed_v, M, V_local, K, vocab_off);
    } else if (M <= 96 && use_wide_fused && !ch.split_nibble && use_p17c && ((K & 63) == 0)) {
        // Concurrent Unification: Single-read wide fused TC-INT8 + Integer-Philox LUT Pass 1 (M = 33..96).
        // Streams W_int8 (165.5 MB) ONCE and eliminates the 8.3..12.4 MB yhat_f32 DRAM round-trip!
        const int gx64 = (V_local + 63) / 64;
        float* d_ub_f32 = reinterpret_cast<float*>(d_cert_coarse);
        if (M <= 48) {
            if (out_pass1_variant) *out_pass1_variant = 3;
            ds41::cert_p17c::cuda::p17c_cert_int8_wide_fused_pass1_kernel<48, 3, 4, 2><<<gx64, 384, 0, stream>>>(
                d_x_norm, ch.w_int8, ch.row_scale, ch.row_bound, d_cert_x_norms,
                d_sample_seeds, d_sample_pos, d_sample_temps,
                d_ub_f32, d_cert_best_lb, d_cert_seed_v, M, V_local, K, vocab_off);
        } else if (M <= 64) {
            if (out_pass1_variant) *out_pass1_variant = 4;
            ds41::cert_p17c::cuda::p17c_cert_int8_wide_fused_pass1_kernel<64, 4, 2, 2><<<gx64, 256, 0, stream>>>(
                d_x_norm, ch.w_int8, ch.row_scale, ch.row_bound, d_cert_x_norms,
                d_sample_seeds, d_sample_pos, d_sample_temps,
                d_ub_f32, d_cert_best_lb, d_cert_seed_v, M, V_local, K, vocab_off);
        } else {
            if (out_pass1_variant) *out_pass1_variant = 5;
            ds41::cert_p17c::cuda::p17c_cert_int8_wide_fused_pass1_kernel<96, 6, 2, 1><<<gx64, 384, 0, stream>>>(
                d_x_norm, ch.w_int8, ch.row_scale, ch.row_bound, d_cert_x_norms,
                d_sample_seeds, d_sample_pos, d_sample_temps,
                d_ub_f32, d_cert_best_lb, d_cert_seed_v, M, V_local, K, vocab_off);
        }
    } else {
        if (out_pass1_variant) *out_pass1_variant = 7;
        // First half of d_cert_coarse holds yhat_f32[M, V_local]; second half holds ub_f32[M, V_local]
        float* d_yhat_f32 = reinterpret_cast<float*>(d_cert_coarse);
        float* d_ub_f32   = d_yhat_f32 + static_cast<size_t>(M) * static_cast<size_t>(V_local);
        if (ch.split_nibble) {
            const int gx64 = (V_local + 63) / 64;
            const int gy16 = (M + 15) / 16;
            ds41::cert_p17c::cuda::p17c_cert_split_wide_yhat_kernel<<<dim3(gx64, gy16), 256, 0, stream>>>(
                d_x_norm, ch.hi4_plane(), ch.lo4_plane(), ch.row_scale, d_yhat_f32, M, V_local, K);
        } else {
            if (!dspark_int8::launch_dspark_int8_head(
                    d_x_norm, ch.w_int8, ch.row_scale, d_yhat_f32, M, V_local, K, stream)) {
                const cudaError_t last = cudaPeekAtLastError();
                return (last != cudaSuccess) ? last : cudaErrorInvalidConfiguration;
            }
        }
        const int gx = std::min(16, std::max(1, (V_local + 255) / 256));
        if (use_p17c) {
            ds41::cert_p17c::cuda::p17c_cert_int8_bounds_from_yhat_kernel<<<dim3(gx, M), 256, 0, stream>>>(
                d_yhat_f32, ch.row_bound, d_cert_x_norms,
                d_sample_seeds, d_sample_pos, d_sample_temps,
                d_ub_f32, d_cert_best_lb, d_cert_seed_v, M, V_local, vocab_off);
        } else {
            rt_cert_int8_bounds_from_yhat_kernel<<<dim3(gx, M), 256, 0, stream>>>(
                d_yhat_f32, ch.row_bound, d_cert_x_norms,
                d_sample_seeds, d_sample_pos, d_sample_temps,
                d_ub_f32, d_cert_best_lb, d_cert_seed_v, M, V_local, vocab_off);
        }
    }
    return cudaPeekAtLastError();
}

// The weight plane pass 1 (default arguments) streams for M <= 16 rows, and its bytes per vocabulary
// row. Same choice as in `launch_rt_cert_int8_lmhead_pass1`; for L2 hints.
inline const void* rt_cert_int8_pass1_plane(const CertInt8HeadView& ch, int M, int V_local, int K, size_t& row_bytes) {
    const bool k64 = (K & 63) == 0;
    ds41::cert_p17c::cuda::DecoupledHi4Plane hi4{};
    row_bytes = static_cast<size_t>(K) / 2u;
    if (ch.split_nibble && k64) return ch.hi4_plane();
    if (!ch.split_nibble && env_cert_p17c_enabled() && k64 && env_cert_hi4_low_m() &&
        M >= 1 && M <= env_cert_hi4_low_m_max_m() &&
        ds41::cert_p17c::cuda::lookup_decoupled_hi4_plane(ch.w_int8, V_local, K, hi4)) {
        return hi4.hi4_plane;
    }
    row_bytes = static_cast<size_t>(K);
    return ch.w_int8;
}

inline cudaError_t launch_rt_cert_int8_lmhead_rescore(
    const __nv_bfloat16* d_x_norm,
    const __nv_bfloat16* d_head_bf16,
    const CertInt8HeadView& ch,
    const float* d_cert_x_norms,
    unsigned long long* d_cert_seed_v,
    const uint64_t* d_sample_seeds,
    const uint64_t* d_sample_pos,
    const float* d_sample_temps,
    double* d_cert_coarse,
    unsigned long long* d_cert_best_lb,
    int32_t* d_cert_surv_ids,
    int32_t* d_cert_n_surv,
    double* d_arg_scores,
    int32_t* d_arg_ids,
    int M, int V_local, int K, int vocab_off,
    cudaStream_t stream,
    bool force_legacy = false,
    bool split_use_lo4_refine = true,
    int surv_cap_override = 0,
    bool use_wide_fused = false,
    bool use_lmhead_pdl = ds41::pdl_epilogue::env_lmhead_pdl_enabled()
) {
    if (M == 0) return cudaSuccess;
    if (M < 0 || M > ds41::conc_unify::kCertInt8ExtMaxM || V_local <= 0 || K <= 0) {
        return cudaErrorInvalidValue;
    }
    const int surv_cap = (surv_cap_override > 0 && surv_cap_override < V_local) ? surv_cap_override : V_local;
    const bool use_p17c = (!force_legacy) && env_cert_p17c_enabled();
    ds41::cert_p17c::cuda::DecoupledHi4Plane hi4_dec{};
    const bool use_decoupled_hi4 =
        (!ch.split_nibble) && use_p17c && ((K & 63) == 0) &&
        env_cert_hi4_low_m() && (M >= 1 && M <= env_cert_hi4_low_m_max_m()) &&
        ds41::cert_p17c::cuda::lookup_decoupled_hi4_plane(ch.w_int8, V_local, K, hi4_dec);
    // Pass 17C: For Stage 17C-1 M<=16, Pass 1's proven `best_lb` already leaves <100 survivors
    // (fits in a single 384-warp wave of MLP=4 rescore_part = 0.065 ms!), so skipping the separate
    // serial `seed_rescore` kernel saves an entire -0.063 ms DRAM round-trip with 0-ULP exactness!
    // Keep `seed_rescore` for Split-Nibble / Decoupled hi4 (wider bound), M > 16, and Legacy mode.
    const bool need_seed_rescore = ch.split_nibble || use_decoupled_hi4 || (M > 16) || (!use_p17c) || ((K & 63) != 0);
    if (need_seed_rescore) {
        rt_cert_int8_seed_rescore_kernel<<<M, 32, 0, stream>>>(
            d_x_norm, d_head_bf16,
            d_cert_seed_v, d_sample_seeds, d_sample_pos, d_sample_temps,
            d_cert_best_lb, M, V_local, K, vocab_off);
    }
    const int n_part_ctas = 48;
    double* d_part_s = d_cert_coarse;
    int32_t* d_part_id = reinterpret_cast<int32_t*>(d_cert_coarse + static_cast<size_t>(M) * n_part_ctas);
    if (M <= 16) {
        if (ch.split_nibble && ((K & 63) == 0)) {
            const float* d_dot_hi4 = reinterpret_cast<const float*>(d_cert_coarse);
            const float* d_ub_f32  = split_use_lo4_refine
                ? (d_dot_hi4 + static_cast<size_t>(M) * static_cast<size_t>(V_local))
                : d_dot_hi4;
            int32_t* d_surv1_ids   = d_cert_surv_ids;
            int32_t* d_surv1_masks = d_cert_surv_ids + V_local;
            ds41::cert_p17c::cuda::p17c_cert_filter_f32_m16_kernel<<<(V_local + 255) / 256, 256, 0, stream>>>(
                d_ub_f32, d_cert_best_lb, d_surv1_ids, d_surv1_masks, d_cert_n_surv, M, V_local, surv_cap);
            if (split_use_lo4_refine) {
                int32_t* d_surv2_ids   = d_cert_surv_ids + 2 * V_local;
                int32_t* d_surv2_masks = d_cert_surv_ids + 3 * V_local;
                ds41::cert_p17c::cuda::p17c_cert_split_lo4_refine_m16_kernel<<<n_part_ctas, 256, 0, stream>>>(
                    d_x_norm, ch.lo4_plane(), d_dot_hi4,
                    ch.row_scale, ch.row_bound, ch.row_bound_hi4(),
                    d_cert_x_norms, d_sample_seeds, d_sample_pos, d_sample_temps, d_cert_best_lb,
                    d_surv1_ids, d_surv1_masks, d_cert_n_surv,
                    d_surv2_ids, d_surv2_masks, d_cert_n_surv + 1,
                    M, V_local, K, vocab_off, surv_cap, n_part_ctas);
                rt_cert_int8_rescore_part_kernel<<<n_part_ctas, 256, 0, stream>>>(
                    d_x_norm, d_head_bf16,
                    d_surv2_ids, d_surv2_masks, d_cert_n_surv + 1,
                    d_sample_seeds, d_sample_pos, d_sample_temps,
                    d_part_s, d_part_id, M, V_local, K, vocab_off, n_part_ctas, surv_cap);
            } else {
                rt_cert_int8_rescore_part_kernel<<<n_part_ctas, 256, 0, stream>>>(
                    d_x_norm, d_head_bf16,
                    d_surv1_ids, d_surv1_masks, d_cert_n_surv,
                    d_sample_seeds, d_sample_pos, d_sample_temps,
                    d_part_s, d_part_id, M, V_local, K, vocab_off, n_part_ctas, surv_cap);
            }
        } else if (use_decoupled_hi4) {
            const float* d_ub_f32 = reinterpret_cast<const float*>(d_cert_coarse);
            int32_t* d_surv1_ids   = d_cert_surv_ids;
            int32_t* d_surv1_masks = d_cert_surv_ids + V_local;
            ds41::cert_p17c::cuda::p17c_cert_filter_f32_m16_kernel<<<(V_local + 255) / 256, 256, 0, stream>>>(
                d_ub_f32, d_cert_best_lb, d_surv1_ids, d_surv1_masks, d_cert_n_surv, M, V_local, surv_cap);
            if (env_cert_hi4_low_m_i8_refine()) {
                int32_t* d_surv2_ids   = d_cert_surv_ids + 2 * V_local;
                int32_t* d_surv2_masks = d_cert_surv_ids + 3 * V_local;
                ds41::cert_p17c::cuda::p17c_cert_flat_i8_refine_m16_kernel<<<n_part_ctas, 256, 0, stream>>>(
                    d_x_norm, ch.w_int8, ch.row_scale, ch.row_bound,
                    d_cert_x_norms, d_sample_seeds, d_sample_pos, d_sample_temps, d_cert_best_lb,
                    d_surv1_ids, d_surv1_masks, d_cert_n_surv,
                    d_surv2_ids, d_surv2_masks, d_cert_n_surv + 1,
                    M, V_local, K, vocab_off, surv_cap, n_part_ctas);
                rt_cert_int8_rescore_part_kernel<<<n_part_ctas, 256, 0, stream>>>(
                    d_x_norm, d_head_bf16,
                    d_surv2_ids, d_surv2_masks, d_cert_n_surv + 1,
                    d_sample_seeds, d_sample_pos, d_sample_temps,
                    d_part_s, d_part_id, M, V_local, K, vocab_off, n_part_ctas, surv_cap);
            } else {
                rt_cert_int8_rescore_part_kernel<<<n_part_ctas, 256, 0, stream>>>(
                    d_x_norm, d_head_bf16,
                    d_surv1_ids, d_surv1_masks, d_cert_n_surv,
                    d_sample_seeds, d_sample_pos, d_sample_temps,
                    d_part_s, d_part_id, M, V_local, K, vocab_off, n_part_ctas, surv_cap);
            }
        } else if (use_p17c && ((K & 63) == 0)) {
            const float* d_ub_f32 = (M <= 8)
                ? (reinterpret_cast<const float*>(d_cert_coarse) + static_cast<size_t>(M) * static_cast<size_t>(V_local))
                : reinterpret_cast<const float*>(d_cert_coarse);
            int32_t* d_surv_masks = d_cert_surv_ids + V_local;
            if (ds41::pdl_epilogue::lmhead_pdl_enabled_for_m(M, use_lmhead_pdl)) {
                const cudaError_t st0 = ds41::pdl_epilogue::launch_pdl_kernel<true>(
                    dim3((V_local + 255) / 256), dim3(256), 0, stream,
                    ds41::cert_p17c::cuda::p17c_cert_filter_f32_m16_kernel<true>,
                    d_ub_f32, d_cert_best_lb, d_cert_surv_ids, d_surv_masks, d_cert_n_surv, M, V_local, surv_cap);
                if (st0 != cudaSuccess) return st0;
                const cudaError_t st1 = ds41::pdl_epilogue::launch_pdl_kernel<true>(
                    dim3(n_part_ctas), dim3(256), 0, stream,
                    rt_cert_int8_rescore_part_kernel<true>,
                    d_x_norm, d_head_bf16,
                    d_cert_surv_ids, d_surv_masks, d_cert_n_surv,
                    d_sample_seeds, d_sample_pos, d_sample_temps,
                    d_part_s, d_part_id, M, V_local, K, vocab_off, n_part_ctas, surv_cap);
                if (st1 != cudaSuccess) return st1;
            } else {
                ds41::cert_p17c::cuda::p17c_cert_filter_f32_m16_kernel<false><<<(V_local + 255) / 256, 256, 0, stream>>>(
                    d_ub_f32, d_cert_best_lb, d_cert_surv_ids, d_surv_masks, d_cert_n_surv, M, V_local, surv_cap);
                rt_cert_int8_rescore_part_kernel<false><<<n_part_ctas, 256, 0, stream>>>(
                    d_x_norm, d_head_bf16,
                    d_cert_surv_ids, d_surv_masks, d_cert_n_surv,
                    d_sample_seeds, d_sample_pos, d_sample_temps,
                    d_part_s, d_part_id, M, V_local, K, vocab_off, n_part_ctas, surv_cap);
            }
        } else {
            int32_t* d_surv_masks = d_cert_surv_ids + V_local;
            rt_cert_int8_filter_kernel<<<(V_local + 255) / 256, 256, 0, stream>>>(
                d_cert_coarse, d_cert_best_lb, d_cert_surv_ids, d_surv_masks, d_cert_n_surv, M, V_local);
            rt_cert_int8_rescore_part_kernel<<<n_part_ctas, 256, 0, stream>>>(
                d_x_norm, d_head_bf16,
                d_cert_surv_ids, d_surv_masks, d_cert_n_surv,
                d_sample_seeds, d_sample_pos, d_sample_temps,
                d_part_s, d_part_id, M, V_local, K, vocab_off, n_part_ctas, V_local);
        }
    } else {
        const bool fused_wide = ((M <= 32) || (M <= 96 && use_wide_fused)) &&
                                (!ch.split_nibble) && use_p17c && ((K & 63) == 0);
        const float* d_ub_f32 = fused_wide
            ? reinterpret_cast<const float*>(d_cert_coarse)
            : (reinterpret_cast<const float*>(d_cert_coarse) +
               static_cast<size_t>(M) * static_cast<size_t>(V_local));
        const size_t mask_off_i32 = (static_cast<size_t>(V_local) + 1u) & ~static_cast<size_t>(1u);
        uint64_t* d_surv_masks_u64 = reinterpret_cast<uint64_t*>(d_cert_surv_ids + mask_off_i32);
        if (M <= 64) {
            ds41::cert_p17c::cuda::p17c_cert_filter_f32_wide_kernel<<<(V_local + 255) / 256, 256, 0, stream>>>(
                d_ub_f32, d_cert_best_lb, d_cert_surv_ids, d_surv_masks_u64, d_cert_n_surv, M, V_local, surv_cap);
            rt_cert_int8_rescore_part_wide_kernel<<<n_part_ctas, 256, 0, stream>>>(
                d_x_norm, d_head_bf16,
                d_cert_surv_ids, d_surv_masks_u64, d_cert_n_surv,
                d_sample_seeds, d_sample_pos, d_sample_temps,
                d_part_s, d_part_id, M, V_local, K, vocab_off, n_part_ctas, surv_cap);
        } else {
            ds41::cert_p17c::cuda::p17c_cert_filter_f32_m96_kernel<<<(V_local + 255) / 256, 256, 0, stream>>>(
                d_ub_f32, d_cert_best_lb, d_cert_surv_ids, d_surv_masks_u64, d_cert_n_surv, M, V_local, surv_cap);
            rt_cert_int8_rescore_part_m96_kernel<<<n_part_ctas, 256, 0, stream>>>(
                d_x_norm, d_head_bf16,
                d_cert_surv_ids, d_surv_masks_u64, d_cert_n_surv,
                d_sample_seeds, d_sample_pos, d_sample_temps,
                d_part_s, d_part_id, M, V_local, K, vocab_off, n_part_ctas, surv_cap);
        }
    }
    if (ds41::pdl_epilogue::lmhead_pdl_enabled_for_m(M, use_lmhead_pdl)) {
        const cudaError_t st = ds41::pdl_epilogue::launch_pdl_kernel<true>(
            dim3(M), dim3(32), 0, stream, rt_cert_int8_rescore_final_kernel<true>,
            d_part_s, d_part_id, d_arg_scores, d_arg_ids, M, n_part_ctas, vocab_off, d_cert_x_norms);
        if (st != cudaSuccess) return st;
    } else {
        rt_cert_int8_rescore_final_kernel<false><<<M, 32, 0, stream>>>(
            d_part_s, d_part_id, d_arg_scores, d_arg_ids, M, n_part_ctas, vocab_off, d_cert_x_norms);
    }
    return cudaPeekAtLastError();
}

