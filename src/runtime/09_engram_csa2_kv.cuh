// src/runtime/09_engram_csa2_kv.cuh — Engram gate injection and CSA2 KV cache update/pooling kernels
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/09_engram_csa2_kv.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
#include "ds41_engram_gate.cuh"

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

