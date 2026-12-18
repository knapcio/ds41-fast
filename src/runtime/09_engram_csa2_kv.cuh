// src/runtime/09_engram_csa2_kv.cuh — Engram gate injection and CSA2 KV cache update/pooling kernels
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/09_engram_csa2_kv.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// 5. Engram Conditional Memory Gate & Residual Injection (L=1 and L=14)
//    Matches golden_teacher_1214.py:1265-1277 bit-for-bit!
// ============================================================================
__global__ void rt_engram_gate_add_kernel(
    __nv_bfloat16* __restrict__ h4,             // [M, 4, H] in-place updated
    const __nv_bfloat16* __restrict__ kv_25600, // [M_kv, 25600] = [key(4*5120), value(5120)]
    const void* __restrict__ q_weight,
    uint32_t q_dtype, bool q_is_4stream,
    const void* __restrict__ k_weight,
    uint32_t k_dtype, bool k_is_4stream,
    int M, int H, float eps,
    const int32_t* __restrict__ kv_row_map = nullptr, // Pass 24D: optional [M] -> row in kv_25600
    const uint8_t* __restrict__ row_image_mask = nullptr // v0.7 VL: 1 => gate 0 (skip Engram residual)
) {
    // Grid: (4 streams, M), Block: 256
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || s >= kHcMult) return;
    if (row_image_mask != nullptr && row_image_mask[m] != 0u) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int kv_m = (kv_row_map != nullptr) ? __ldg(kv_row_map + m) : m;

    __nv_bfloat16* hs = h4 + (static_cast<size_t>(m) * kHcMult + s) * H;
    const __nv_bfloat16* ks = kv_25600 + static_cast<size_t>(kv_m) * kEngramKvOutDim + static_cast<size_t>(s) * H;
    const __nv_bfloat16* val = kv_25600 + static_cast<size_t>(kv_m) * kEngramKvOutDim + static_cast<size_t>(kHcMult) * H;

    double h_sq = 0.0, k_sq = 0.0, dot = 0.0;
    for (int d = tid; d < H; d += blockDim.x) {
        double hv = static_cast<double>(__bfloat162float(hs[d]));
        double kv = static_cast<double>(__bfloat162float(ks[d]));
        double qw = static_cast<double>(dev_load_dense_elem(q_weight, q_dtype, (q_is_4stream ? static_cast<size_t>(s) * H : 0u) + d));
        double kw = static_cast<double>(dev_load_dense_elem(k_weight, k_dtype, (k_is_4stream ? static_cast<size_t>(s) * H : 0u) + d));
        h_sq += hv * hv;
        k_sq += kv * kv;
        dot  += hv * (qw * kw) * kv;
    }
    __shared__ double sm_h[256], sm_k[256], sm_d[256];
    sm_h[tid] = h_sq; sm_k[tid] = k_sq; sm_d[tid] = dot;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sm_h[tid] += sm_h[tid + st];
            sm_k[tid] += sm_k[tid + st];
            sm_d[tid] += sm_d[tid + st];
        }
        __syncthreads();
    }
    const double rstd = (1.0 / sqrt(sm_h[0] / static_cast<double>(H) + static_cast<double>(eps)))
                      * (1.0 / sqrt(sm_k[0] / static_cast<double>(H) + static_cast<double>(eps)));
    const double d_scaled = sm_d[0] * rstd / sqrt(static_cast<double>(H));
    const float mag = sqrtf(fmaxf(fabsf(static_cast<float>(d_scaled)), 1e-6f));
    const float signed_mag = (d_scaled < 0.0) ? -mag : mag;
    const float gate = 1.0f / (1.0f + expf(-signed_mag));

    for (int d = tid; d < H; d += blockDim.x) {
        float hv = __bfloat162float(hs[d]);
        float vv = __bfloat162float(val[d]);
        hs[d] = __float2bfloat16(hv + gate * vv);
    }
}

// Same result bits as rt_engram_gate_add_kernel. BF16 gate weights only (the launcher checks).
//   - hv*kv and qw*kw have at most 16 significant bits, so they are exact in FP32 inside the
//     exponent window checked below, and hv*(qw*kw)*kv is exact in FP64 either way. Each sum
//     therefore takes the identical single rounding per element, in the identical order:
//     thread t adds elements t, t+256, ... and the shared tree folds 256 partials as before.
//   - 3 FP64 operations per element instead of 10; rows move through shared memory as uint4.
__global__ void rt_engram_gate_add_prefill_kernel(
    __nv_bfloat16* __restrict__ h4,
    const __nv_bfloat16* __restrict__ kv_25600,
    const __nv_bfloat16* __restrict__ q_weight, bool q_is_4stream,
    const __nv_bfloat16* __restrict__ k_weight, bool k_is_4stream,
    int M, float eps,
    const int32_t* __restrict__ kv_row_map = nullptr,
    const uint8_t* __restrict__ row_image_mask = nullptr
) {
    constexpr int H = kHiddenSize, VEC = H / 8; // 640 uint4 per row
    const int s = static_cast<int>(blockIdx.x), m = static_cast<int>(blockIdx.y);
    if (m >= M || s >= kHcMult) return;
    if (row_image_mask != nullptr && row_image_mask[m] != 0u) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int kv_m = (kv_row_map != nullptr) ? __ldg(kv_row_map + m) : m;
    const uint64_t ef = dev_evict_first_pol();

    uint4* hs = reinterpret_cast<uint4*>(h4 + (static_cast<size_t>(m) * kHcMult + s) * H);
    const __nv_bfloat16* kvr = kv_25600 + static_cast<size_t>(kv_m) * kEngramKvOutDim;
    const uint4* ks  = reinterpret_cast<const uint4*>(kvr + static_cast<size_t>(s) * H);
    const uint4* val = reinterpret_cast<const uint4*>(kvr + static_cast<size_t>(kHcMult) * H);
    const uint4* qw4 = reinterpret_cast<const uint4*>(q_weight + (q_is_4stream ? static_cast<size_t>(s) * H : 0u));
    const uint4* kw4 = reinterpret_cast<const uint4*>(k_weight + (k_is_4stream ? static_cast<size_t>(s) * H : 0u));

    __shared__ uint4 sm_hs[VEC], sm_ks[VEC], sm_qw[VEC], sm_kw[VEC];
    __shared__ double sm_h[256], sm_k[256], sm_d[256];
    #pragma unroll
    for (int i = 0; i < (VEC + 255) / 256; ++i) {
        const int v = i * 256 + tid;
        if (v < VEC) {
            sm_hs[v] = dev_ld_u4_pol(hs + v, ef);
            sm_ks[v] = dev_ld_u4_pol(ks + v, ef);
            sm_qw[v] = __ldg(qw4 + v);
            sm_kw[v] = __ldg(kw4 + v);
        }
    }
    __syncthreads();

    const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(sm_hs);
    const __nv_bfloat16* xk = reinterpret_cast<const __nv_bfloat16*>(sm_ks);
    const __nv_bfloat16* xq = reinterpret_cast<const __nv_bfloat16*>(sm_qw);
    const __nv_bfloat16* xw = reinterpret_cast<const __nv_bfloat16*>(sm_kw);
    // Zero, or 2^-62 <= |x| < 2^63: products of two stay normal and finite in FP32.
    auto window = [](float f) {
        const uint32_t a = __float_as_uint(f) & 0x7fffffffu;
        return a == 0u || (a - 0x20800000u) < 0x3e800000u;
    };
    double h_sq = 0.0, k_sq = 0.0, dot = 0.0;
    #pragma unroll 4
    for (int d = tid; d < H; d += 256) {
        const float hv = __bfloat162float(xh[d]), kv = __bfloat162float(xk[d]);
        const float qw = __bfloat162float(xq[d]), kw = __bfloat162float(xw[d]);
        const double hd = dev_f32_to_f64_bits(hv), kd = dev_f32_to_f64_bits(kv);
        h_sq = fma(hd, hd, h_sq);
        k_sq = fma(kd, kd, k_sq);
        if (__builtin_expect(window(hv) && window(kv) && window(qw) && window(kw), 1)) {
            dot = fma(dev_f32_to_f64_bits(hv * kv), dev_f32_to_f64_bits(qw * kw), dot);
        } else {
            dot = fma(hd * (dev_f32_to_f64_bits(qw) * dev_f32_to_f64_bits(kw)), kd, dot);
        }
    }
    sm_h[tid] = h_sq; sm_k[tid] = k_sq; sm_d[tid] = dot;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sm_h[tid] += sm_h[tid + st];
            sm_k[tid] += sm_k[tid + st];
            sm_d[tid] += sm_d[tid + st];
        }
        __syncthreads();
    }
    __shared__ float sm_gate;
    if (tid == 0) {
        const double rstd = (1.0 / sqrt(sm_h[0] / static_cast<double>(H) + static_cast<double>(eps)))
                          * (1.0 / sqrt(sm_k[0] / static_cast<double>(H) + static_cast<double>(eps)));
        const double d_scaled = sm_d[0] * rstd / sqrt(static_cast<double>(H));
        const float mag = sqrtf(fmaxf(fabsf(static_cast<float>(d_scaled)), 1e-6f));
        sm_gate = 1.0f / (1.0f + expf(-((d_scaled < 0.0) ? -mag : mag)));
    }
    __syncthreads();
    const float gate = sm_gate;
    #pragma unroll
    for (int i = 0; i < (VEC + 255) / 256; ++i) {
        const int v = i * 256 + tid;
        if (v >= VEC) continue;
        const uint4 h = sm_hs[v], a = dev_ld_u4_pol(val + v, ef);
        const uint32_t hw[4] = {h.x, h.y, h.z, h.w}, aw[4] = {a.x, a.y, a.z, a.w};
        uint32_t o[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[k]));
            const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aw[k]));
            const __nv_bfloat162 r = __floats2bfloat162_rn(hf.x + gate * vf.x, hf.y + gate * vf.y);
            o[k] = *reinterpret_cast<const uint32_t*>(&r);
        }
        dev_st_u4_pol(hs + v, make_uint4(o[0], o[1], o[2], o[3]), ef);
    }
}

// Runs the fast kernel when its layout conditions hold (DS41_ENGRAM_GATE_PREFILL, default on).
inline bool env_engram_gate_prefill() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("DS41_ENGRAM_GATE_PREFILL");
        return !v || v[0] != '0';
    }();
    return on;
}

inline void launch_engram_gate_add(
    __nv_bfloat16* h4, const __nv_bfloat16* kv, const void* qw, uint32_t q_dtype, bool q_is_4,
    const void* kw, uint32_t k_dtype, bool k_is_4, int M, const int32_t* row_map,
    const uint8_t* image_mask, cudaStream_t stream
) {
    const bool fast = env_engram_gate_prefill() &&
        q_dtype == ds41::pack::DTYPE_BF16 && k_dtype == ds41::pack::DTYPE_BF16 &&
        ((reinterpret_cast<uintptr_t>(h4) | reinterpret_cast<uintptr_t>(kv) |
          reinterpret_cast<uintptr_t>(qw) | reinterpret_cast<uintptr_t>(kw)) & 15u) == 0u;
    if (fast) {
        rt_engram_gate_add_prefill_kernel<<<dim3(kHcMult, M), 256, 0, stream>>>(
            h4, kv, static_cast<const __nv_bfloat16*>(qw), q_is_4,
            static_cast<const __nv_bfloat16*>(kw), k_is_4, M, kRmsNormEps, row_map, image_mask);
    } else {
        rt_engram_gate_add_kernel<<<dim3(kHcMult, M), 256, 0, stream>>>(
            h4, kv, qw, q_dtype, q_is_4, kw, k_dtype, k_is_4, M, kHiddenSize, kRmsNormEps, row_map, image_mask);
    }
}

// ============================================================================
// 6. CSA2 KV Cache Update, 2:1 Softmax Pooling, Sparse Indexer, & FlashAttn
// ============================================================================

// Commit sliding-window KV for current batch into per-slot ring buffer [max_slots, num_layers, 128, 512]
// Race-free for arbitrary M > 128: only the final writer per (slot, ring_slot) commits!
__global__ void rt_kv_win_ring_commit_kernel(
    const __nv_bfloat16* __restrict__ kv_win_cur, // [M, 512]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ win_ring,         // [max_slots, num_layers, 128, 512]
    int M, int layer_id, int num_layers,
    int contiguous_single_slot
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || d >= kHeadDim) return;
    const int slot = slot_ids[m];
    const int pos = positions[m];
    // Fast O(1) race-free guard for contiguous chunks (rows m and m+128 share pos & 127)
    if (m + kSwaWindow < M &&
        slot_ids[m + kSwaWindow] == slot &&
        positions[m + kSwaWindow] == pos + kSwaWindow) {
        return;
    }
    const int ring_slot = pos & (kSwaWindow - 1);
    // General fallback for non-contiguous / interleaved multi-slot batches with M > 128
    if (!contiguous_single_slot && M > kSwaWindow) {
        __shared__ int sm_skip;
        if (threadIdx.x == 0) {
            int sk = 0;
            for (int k = m + 1; k < M; ++k) {
                if (slot_ids[k] == slot &&
                    (positions[k] & (kSwaWindow - 1)) == ring_slot &&
                    positions[k] >= pos) {
                    sk = 1;
                    break;
                }
            }
            sm_skip = sk;
        }
        __syncthreads();
        if (sm_skip) return;
    }
    const size_t dst = (((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWindow) + ring_slot) * kHeadDim + d;
    win_ring[dst] = kv_win_cur[static_cast<size_t>(m) * kHeadDim + d];
}

// Rebase in-batch sliding-window lookup indices when CED Prefill Trapezoid crops `delta` prefix rows.
__global__ void rt_rebase_batch_win_prev_kernel(
    int32_t* __restrict__ batch_win_prev,
    size_t count,
    int32_t delta
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int32_t v = batch_win_prev[i];
    batch_win_prev[i] = (v >= delta) ? (v - delta) : -1;
}

// 2:1 Softmax pooling for odd tokens (ratio == 2) & carry update for even tokens
// Pass 7A: Zero-Host-Alloc GPU Builder for 2:1 CSA2 Even/Odd Pairing (O(1) fast path for contiguous batches!)
__global__ void rt_csa2_build_pairs_kernel(
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_pair_even,
    int32_t* __restrict__ out_save_even,
    int M
) {
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M) return;
    const int sl = slot_ids[m];
    const int p  = positions[m];
    if ((p & 1) == 1) {
        int found = -1;
        if (m > 0 && slot_ids[m - 1] == sl && positions[m - 1] == p - 1) {
            found = m - 1;
        } else {
            for (int j = 0; j < M; ++j) {
                if (slot_ids[j] == sl && positions[j] == p - 1) {
                    found = j;
                    break;
                }
            }
        }
        out_pair_even[m] = found;
        out_save_even[m] = 0;
    } else {
        int paired = 0;
        if (m + 1 < M && slot_ids[m + 1] == sl && positions[m + 1] == p + 1) {
            paired = 1;
        } else {
            for (int j = 0; j < M; ++j) {
                if (slot_ids[j] == sl && positions[j] == p + 1) {
                    paired = 1;
                    break;
                }
            }
        }
        out_pair_even[m] = -1;
        out_save_even[m] = paired ? 0 : 1;
    }
}

__global__ void rt_csa2_pool_2to1_kernel(
    const float* __restrict__ ckv,          // [M, 512]
    const float* __restrict__ cscore,       // [M, wgate_rows]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ pair_even_m,// [M]: batch idx of matching even token, or -1 (use carry!)
    float* __restrict__ carry_ckv,          // [max_slots, 3, 512]
    float* __restrict__ carry_cscore,       // [max_slots, 3, 512]
    int32_t* __restrict__ carry_pos,        // [max_slots, 3]
    __nv_bfloat16* __restrict__ latent_out, // [M, 512] (populated for odd tokens)
    int M, int src_idx, int wgate_rows
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || d >= kHeadDim) return;

    const int pos = positions[m];
    if ((pos & 1) == 0) return; // odd tokens pull their even partner; trailing even saved in separate pass!

    const int slot = slot_ids[m];
    const int em = pair_even_m[m];
    const int sc_d = (wgate_rows == 1) ? 0 : d;

    float v0, s0;
    if (em >= 0) {
        v0 = ckv[static_cast<size_t>(em) * kHeadDim + d];
        s0 = cscore[static_cast<size_t>(em) * wgate_rows + sc_d];
    } else {
        const size_t cbase = (static_cast<size_t>(slot) * 3 + src_idx) * kHeadDim;
        v0 = carry_ckv[cbase + d];
        s0 = carry_cscore[cbase + sc_d];
    }
    const float v1 = ckv[static_cast<size_t>(m) * kHeadDim + d];
    const float s1 = cscore[static_cast<size_t>(m) * wgate_rows + sc_d];
    const float mx = fmaxf(s0, s1);
    const float e0 = expf(s0 - mx);
    const float e1 = expf(s1 - mx);
    const float inv = 1.0f / (e0 + e1);
    latent_out[static_cast<size_t>(m) * kHeadDim + d] = __float2bfloat16((v0 * e0 + v1 * e1) * inv);
    if (d == 0 && em < 0) {
        carry_pos[slot * 3 + src_idx] = -1; // consumed carry
    }
}

__global__ void rt_csa2_save_even_carry_kernel(
    const float* __restrict__ ckv,
    const float* __restrict__ cscore,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ save_mask, // [M] 1 if trailing unmatched even token
    float* __restrict__ carry_ckv,
    float* __restrict__ carry_cscore,
    int32_t* __restrict__ carry_pos,
    int M, int src_idx, int wgate_rows
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || d >= kHeadDim || save_mask[m] == 0) return;

    const int slot = slot_ids[m];
    const size_t cbase = (static_cast<size_t>(slot) * 3 + src_idx) * kHeadDim;
    carry_ckv[cbase + d] = ckv[static_cast<size_t>(m) * kHeadDim + d];
    if (d < wgate_rows) {
        carry_cscore[cbase + d] = cscore[static_cast<size_t>(m) * wgate_rows + d];
    }
    if (d == 0) {
        carry_pos[slot * 3 + src_idx] = positions[m];
    }
}

// Write compressed KV (512 BF16) + index key (128 BF16) into paged pool at c_idx = pos / ratio
// Applies exact RoPE at position `c_idx * ratio` and FP4 quant-dequant in-place before writing!
__global__ void rt_csa2_write_compressed_pool_kernel(
    const __nv_bfloat16* __restrict__ latent, // [M, 512] (already rms_normed)
    const void* __restrict__ idx_wk,          // [128, 512]
    uint32_t wk_dtype,
    const void* __restrict__ idx_k_norm,      // [128]
    uint32_t knorm_dtype,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,  // [max_slots, 4, max_pages_per_slot]
    const float* __restrict__ freqs32,        // [32] (compressed RoPE freqs)
    __nv_bfloat16* __restrict__ comp_kv_pool, // [total_pages, 64, 512]
    uint8_t* __restrict__ comp_kv_fp4_pool,   // [total_pages, 64, 288] exact FP4+FP8 (nullable)
    __nv_bfloat16* __restrict__ idx_k_pool,   // [total_pages, 64, 128]
    int M, int src_idx, int ratio, int max_pages_per_slot, float eps,
    ds41::longctx::PackedIndexPage* __restrict__ idx_k_packed_pool = nullptr
) {
    // 1 CTA (256 threads) per token m that emits a compressed entry
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int pos = positions[m];
    if (ratio == 2 && ((pos & 1) == 0)) return; // only odd positions emit 2:1 entries!

    const int tid = static_cast<int>(threadIdx.x);
    const int slot = slot_ids[m];
    const int c_idx = pos / ratio;
    const int rope_pos = c_idx * ratio; // matches golden_teacher_1214.py:1358,1392!
    const int page_i = c_idx / kKvPageTokens;
    const int page_off = c_idx - page_i * kKvPageTokens;
    const int phys_page = page_tables[(slot * kNumKvSources + src_idx) * max_pages_per_slot + page_i];
    if (phys_page < 0) return;

    __shared__ float sm_lat[kHeadDim];   // 512
    __shared__ float sm_ik[kIndexHeadDim]; // 128
    __shared__ double sm_red[128];

    const __nv_bfloat16* lat_m = latent + static_cast<size_t>(m) * kHeadDim;
    for (int d = tid; d < kHeadDim; d += blockDim.x) {
        sm_lat[d] = __bfloat162float(lat_m[d]);
    }
    __syncthreads();

    // 1. Compute index_k = rms_norm(latent @ idx_wk^T, idx_k_norm) — vectorized uint4 BF16!
    if (tid < kIndexHeadDim) {
        float dot = 0.0f;
        const size_t w_base = static_cast<size_t>(tid) * kHeadDim;
        if (wk_dtype == ds41::pack::DTYPE_BF16) {
            const uint4* w4 = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(idx_wk) + w_base);
            for (int k = 0; k < kHeadDim; k += 8) {
                const uint4 wv = __ldg(w4 + (k >> 3));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
                dot = fmaf(sm_lat[k + 0], f0.x, fmaf(sm_lat[k + 1], f0.y, dot));
                dot = fmaf(sm_lat[k + 2], f1.x, fmaf(sm_lat[k + 3], f1.y, dot));
                dot = fmaf(sm_lat[k + 4], f2.x, fmaf(sm_lat[k + 5], f2.y, dot));
                dot = fmaf(sm_lat[k + 6], f3.x, fmaf(sm_lat[k + 7], f3.y, dot));
            }
        } else {
            for (int k = 0; k < kHeadDim; ++k) {
                dot = fmaf(sm_lat[k], dev_load_dense_elem(idx_wk, wk_dtype, w_base + k), dot);
            }
        }
        float bf = __bfloat162float(__float2bfloat16(dot));
        sm_ik[tid] = bf;
        sm_red[tid] = static_cast<double>(bf) * static_cast<double>(bf);
    }
    __syncthreads();
    if (tid < 128) {
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) sm_red[tid] += sm_red[tid + s];
            __syncthreads();
        }
    } else {
        for (int s = 64; s > 0; s >>= 1) __syncthreads();
    }
    const float inv_rms = static_cast<float>(
        1.0 / sqrt(sm_red[0] / static_cast<double>(kIndexHeadDim) + static_cast<double>(eps)));
    if (tid < kIndexHeadDim) {
        float nw = dev_load_dense_elem(idx_k_norm, knorm_dtype, tid);
        sm_ik[tid] = __bfloat162float(__float2bfloat16(nw * (sm_ik[tid] * inv_rms)));
    }
    __syncthreads();

    // 2. Apply RoPE at `rope_pos` to BOTH sm_lat[448..512) and sm_ik[64..128)
    if (tid < 32) {
        const float angle = static_cast<float>(rope_pos) * freqs32[tid];
        const float cs = cosf(angle);
        const float sn = sinf(angle);
        // lat tail 64
        float lx0 = sm_lat[kHeadDim - 64 + 2 * tid];
        float lx1 = sm_lat[kHeadDim - 64 + 2 * tid + 1];
        sm_lat[kHeadDim - 64 + 2 * tid]     = __bfloat162float(__float2bfloat16(lx0 * cs - lx1 * sn));
        sm_lat[kHeadDim - 64 + 2 * tid + 1] = __bfloat162float(__float2bfloat16(lx0 * sn + lx1 * cs));
        // ik tail 64
        float kx0 = sm_ik[kIndexHeadDim - 64 + 2 * tid];
        float kx1 = sm_ik[kIndexHeadDim - 64 + 2 * tid + 1];
        sm_ik[kIndexHeadDim - 64 + 2 * tid]     = __bfloat162float(__float2bfloat16(kx0 * cs - kx1 * sn));
        sm_ik[kIndexHeadDim - 64 + 2 * tid + 1] = __bfloat162float(__float2bfloat16(kx0 * sn + kx1 * cs));
    }
    __syncthreads();

    // 3. Quant-dequant index_k (FP4 block-32 UE8M0) into 68B PackedIndexPage and optional shadow.
    if (tid < kIndexHeadDim) {
        float v = sm_ik[tid];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const uint8_t s = dev_ue8m0_from_amax_fp4(amax);
        const float scaled = v * dev_ue8m0_to_inv_float(s);
        const float q = dev_quant_fp4_e2m1_scalar(scaled);
        const size_t dst = (static_cast<size_t>(phys_page) * kKvPageTokens + page_off) * kIndexHeadDim + tid;
        if (idx_k_pool) idx_k_pool[dst] = __float2bfloat16(q * dev_ue8m0_to_float(s));
        if (idx_k_packed_pool != nullptr) {
            const uint8_t nib = ds41::longctx::lctx_encode_fp4_e2m1_nibble(scaled);
            const uint8_t nib_odd = static_cast<uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(nib), 1));
            kv_layout::store_index_lane(idx_k_packed_pool[phys_page], page_off, tid, nib, nib_odd, s);
        }
    }

    // 4. Quant-dequant compress_kv (FP4 block-16 FP8-E4M3) into 288B FP4 entries and optional shadow.
    //    256 threads handle 2 blocks of 16 each (512 dims total)!
    uint8_t* fp4_entry = (comp_kv_fp4_pool != nullptr)
        ? (comp_kv_fp4_pool + (static_cast<size_t>(phys_page) * kKvPageTokens + page_off) * kKvEntryBytes)
        : nullptr;
    for (int pass = 0; pass < 2; ++pass) {
        const int d = pass * 256 + tid;
        float v = sm_lat[d];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const float clamped = fmaxf(amax, 6.0f * (1.0f / 512.0f));
        const uint8_t sc_u8 = dev_float_to_fp8_e4m3(clamped * (1.0f / 6.0f));
        const float sc = dev_fp8_e4m3_to_float(sc_u8);
        const float q = dev_quant_fp4_e2m1_scalar(v / sc);
        const size_t dst = (static_cast<size_t>(phys_page) * kKvPageTokens + page_off) * kHeadDim + d;
        if (comp_kv_pool) comp_kv_pool[dst] = __float2bfloat16(q * sc);

        if (fp4_entry != nullptr) {
            const uint8_t sign = (q < 0.0f) ? 8u : 0u;
            const float a = fabsf(q);
            uint8_t code = 0u;
            if (a == 0.5f)      code = 1u;
            else if (a == 1.0f) code = 2u;
            else if (a == 1.5f) code = 3u;
            else if (a == 2.0f) code = 4u;
            else if (a == 3.0f) code = 5u;
            else if (a == 4.0f) code = 6u;
            else if (a == 6.0f) code = 7u;
            const uint32_t nib = static_cast<uint32_t>(sign | code);
            const uint32_t nib_odd = __shfl_xor_sync(0xFFFFFFFFu, nib, 1);
            if ((tid & 1) == 0) {
                fp4_entry[d >> 1] = static_cast<uint8_t>(nib | (nib_odd << 4));
            }
            if ((tid & 15) == 0) {
                fp4_entry[256 + (d >> 4)] = sc_u8;
            }
        }
    }
}

// The old contiguous writer first rounded QDQ to BF16, then re-estimated
// the scale from that block. Preserve both steps (including -0 -> +0)
// without a global BF16 intermediate. Each warp owns one block of 32.
struct PrefillIndexWriter {
    ds41::longctx::PackedIndexPage* pages;

    __device__ __forceinline__ void operator()(int pg, int row, int d, __nv_bfloat16 bf) const {
        const float v = __bfloat162float(bf);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const uint8_t sc = ds41::longctx::lctx_ue8m0_from_amax_fp4(amax);
        const uint32_t nib = ds41::longctx::lctx_encode_fp4_e2m1_nibble(
            v * ds41::longctx::lctx_ue8m0_to_inv_float(sc));
        const uint32_t odd = __shfl_xor_sync(0xffffffffu, nib, 1);
        kv_layout::store_index_lane(pages[pg], row, d, nib, odd, sc);
    }
};

// A contiguous append used to repack the entire first page. Earlier rows
// may have been written by decode or CQSP with a different scale or -0.
// Only that partial prefix needs the second rounding pass.
__global__ void rt_repack_index_prefix_kernel(
    const int32_t* page_table_entry, PrefillIndexWriter writer
) {
    const int pg = *page_table_entry;
    if (pg < 0) return;
    const int row = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    const auto& page = writer.pages[pg];
    const float sc = ds41::longctx::lctx_ue8m0_to_float(page.scales[row][d >> 5]);
    const auto bf = __float2bfloat16(kv_layout::unpack_fp4(page.values[row], d, sc));
    __syncwarp();
    writer(pg, row, d, bf);
}

