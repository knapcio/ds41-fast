// src/runtime/04_prefill_wire_philox.cuh — Prefill wire helpers, mid-file kernel includes, and Philox helpers
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/04_prefill_wire_philox.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

// Pass 7B: 0-ULP exact prefill compute kernels (M >= 129 only)
#include "ds41_prefill_opt.cuh"

// DS41_PREFILL_CUBLASLT, minus the chunks that must not depend on it (PrefillCublasLtBlockGuard).
inline bool prefill_cublaslt_allowed() {
    return !g_tl_prefill_cublaslt_blocked && env_prefill_cublaslt_enabled();
}

#include "ds41_prefill_mhc_opt.cuh"
#include "ds41_mhc_prefill_premix.cuh"
#include "ds41_prefill_w2_direct_mr.cuh"
#include "ds41_prefill_w2_l2reuse.cuh"
#include "ds41_prefill_fused.cuh"
#include "ds41_prefill_w2_dual_mb.cuh"
#include "ds41_tp2_prefill_tma.cuh"
#include "ds41_prefill_mhc64.cuh"
#define DS41_PREFILL_MHC_P21B_DEFINE_KERNELS 1
#include "ds41_prefill_mhc_direct_ag.cuh"
#undef DS41_PREFILL_MHC_P21B_DEFINE_KERNELS

// Shared by block-SP, cyclic-4 and both ping-pong paths. Return true only
// when the router scores and all requested activation layouts are complete
// on this stream. No BF16 consumer remains in that case.
// One rank may pass the FP32 output of the attention. `first` is an update of h4 that is still due before that of `sub`;
// both are then done in place in one pass, and h4_out stays null.
struct MhcFirstUpdate { const float* sub = nullptr; const float* post = nullptr; const float* comb = nullptr; };
template <class Sub>
inline bool launch_ffn_mhc_p21b(
    const LayerWeights& lw, int grid, int rows, __nv_bfloat16* h4, const Sub* sub,
    const float* post, const float* comb, const float* pre, const uint4* hilo,
    __nv_bfloat16* h4_out, float* next_pre, float* next_post, float* next_comb,
    __nv_bfloat16* scratch, __nv_bfloat16* x, uint8_t* fp8, uint8_t* scales,
    uint8_t* packed, int stride, float* inv, float* scores, cudaStream_t stream, bool eligible,
    const MhcFirstUpdate& first = {}
) {
    constexpr int kF32 = std::is_same<Sub, float>::value ? 1 : 0;
    const auto* norm = static_cast<const __nv_bfloat16*>(lw.ffn_norm.data);
    const auto* gate = static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data);
    const bool fuse = eligible && env_pp_fuse_p43b() && rows > 128 && env_prefill_attn_opt() &&
        lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16 &&
        ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(norm) |
          reinterpret_cast<uintptr_t>(x)) & 15u) == 0;
    auto launch = [&](auto defer) {
        if (first.sub != nullptr) {
            launch_mhc_p21b<1, decltype(defer)::value, 1 + 2 * kF32>(grid, stream,
                h4, first.sub, first.post, first.comb, sub, post, comb, pre, hilo,
                lw.hc_ffn_scale.data, lw.hc_ffn_scale.dtype, lw.hc_ffn_base.data, lw.hc_ffn_base.dtype,
                norm, nullptr, next_pre, next_post, next_comb, scratch, x, fp8, scales, packed,
                rows, kHiddenSize, kRmsNormEps, 1, true, 0, 0, stride, inv);
            return;
        }
        launch_mhc_p21b<0, decltype(defer)::value, kF32>(grid, stream,
            h4, sub, post, comb, nullptr, nullptr, nullptr, pre, hilo,
            lw.hc_ffn_scale.data, lw.hc_ffn_scale.dtype, lw.hc_ffn_base.data, lw.hc_ffn_base.dtype,
            norm, h4_out, next_pre, next_post, next_comb, scratch, x, fp8, scales, packed,
            rows, kHiddenSize, kRmsNormEps, 1, true, 0, 0, stride, inv);
    };
    if (fuse) {
        launch(std::true_type{});
        ds41::prefill_attn_opt::launch_ffn_router_p43b(
            x, gate, scores, rows, {norm, inv, fp8, scales, packed, stride}, stream);
    } else {
        launch(std::false_type{});
    }
    return fuse;
}

#include "ds41_prefill_ldmatrix_moe.cuh"
#include "ds41_prefill_w1w3_warp_tma.cuh"

// Pass 15Q: Zero-overhead stream-scoped Persisting L2 AccessPolicyWindow guard
// (Device limit is managed once per prefill on Ds41Tp4Runtime and reset after prefill sync
//  so decode is 100% untouched and no mid-prefill host/GPU stalls ever occur!)
struct StreamL2PolicyGuard {
    cudaStream_t stream_ = nullptr;
    bool active_ = false;

    StreamL2PolicyGuard(cudaStream_t s, void* ptr, size_t bytes, size_t max_pin, size_t max_win) noexcept
        : stream_(s), active_(false) {
        if (!s || !ptr || bytes == 0u || max_pin == 0u || max_win == 0u) return;
        const size_t win_bytes = (bytes < max_win) ? bytes : max_win;
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = ptr;
        attr.accessPolicyWindow.num_bytes = win_bytes;
        attr.accessPolicyWindow.hitRatio  = (win_bytes <= max_pin)
            ? 1.0f
            : (static_cast<float>(max_pin) / static_cast<float>(win_bytes));
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
            active_ = true;
        }
    }

    ~StreamL2PolicyGuard() noexcept { release(); }

    void release() noexcept {
        if (!active_) return;
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0u;
        (void)cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr);
        active_ = false;
    }

    StreamL2PolicyGuard(const StreamL2PolicyGuard&) = delete;
    StreamL2PolicyGuard& operator=(const StreamL2PolicyGuard&) = delete;
};

// Preserve canonical ascending ei for ticket-ordered W2. P24B also
// clears the persistent counters here after hybrid W1W3 has retired.
__global__ void rt_moe_build_tiles_seq_kernel(
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ d_num_active,
    int32_t m_tile_sz,
    int32_t max_tiles,
    int32_t* __restrict__ out_tile_ei,
    int32_t* __restrict__ out_tile_moff,
    int32_t* __restrict__ out_num_tiles,
    uint32_t* __restrict__ w2_counters = nullptr,
    const int32_t* __restrict__ expert_ends = nullptr
) {
    __shared__ int sums[12];
    const int ei = threadIdx.x;
    if (w2_counters && ei < 32) w2_counters[ei] = 0;
    // A uses [offs,mid), B uses [mid,offs+1), unified uses [offs,offs+1).
    const int32_t* ends = expert_ends ? expert_ends : expert_offs + 1;
    const int count = ei < *d_num_active ? ends[ei] - expert_offs[ei] : 0;
    const int n = (count + m_tile_sz - 1) / m_tile_sz;
    const auto tiles = ds41_expert_prefix(n, sums);
    for (int j = 0; j < n && tiles.begin + j < max_tiles; ++j) {
        out_tile_ei[tiles.begin + j] = ei;
        out_tile_moff[tiles.begin + j] = j * m_tile_sz;
    }
    if (ei == 0) *out_num_tiles = min(max_tiles, tiles.total);
}

// Pass 15Q: Coalesced 16-byte (`uint4`) Strided Causal Encoder Indexer A2A pack/unpack helpers
// Row format Q: PackedIndexQuery (2176 B = 136 uint4) + iw[32] (128 B = 8 uint4) = 2304 B (144 uint4)
// Row format TopK (CQSP-64 reverse A2A): topk[512] (2048 B = 128 uint4) + topk_n (4 B + 12 B pad = 1 uint4) = 2064 B (129 uint4)
static constexpr size_t kP15qIdxQRowBytes    = 2304u;
static constexpr size_t kP15qIdxQRowU4       = 144u;
static constexpr size_t kP15qIdxIqU4         = 136u;
static constexpr size_t kP15qIdxTopkRowBytes = 2064u;
static constexpr size_t kP15qIdxTopkRowU4    = 129u;

__global__ void rt_p15q_idx_a2a_pack_q_kernel(
    const ds41::longctx::PackedIndexQuery* __restrict__ iq_in,
    const float* __restrict__ iw_in,
    uint8_t* __restrict__ a2a_tx, // [4, q_rows, 2304]
    int m_sp,
    int q_rows
) {
    static_assert(sizeof(ds41::longctx::PackedIndexQuery) == kP15qIdxIqU4 * 16u, "PackedIndexQuery size mismatch");
    const size_t total = static_cast<size_t>(m_sp) * kP15qIdxQRowU4;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* iq_u4 = reinterpret_cast<const uint4*>(iq_in);
    const uint4* iw_u4 = reinterpret_cast<const uint4*>(iw_in);
    uint4* tx_u4 = reinterpret_cast<uint4*>(a2a_tx);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t j   = idx / kP15qIdxQRowU4;
        const size_t col = idx - j * kP15qIdxQRowU4;
        const size_t dst = j & 3u;
        const size_t k   = j >> 2;
        const uint4 v = (col < kP15qIdxIqU4)
            ? iq_u4[j * kP15qIdxIqU4 + col]
            : iw_u4[j * 8u + (col - kP15qIdxIqU4)];
        tx_u4[(dst * static_cast<size_t>(q_rows) + k) * kP15qIdxQRowU4 + col] = v;
    }
}

__global__ void rt_p15q_idx_a2a_unpack_q_kernel(
    const uint8_t* __restrict__ a2a_rx, // [4 * q_rows, 2304]
    ds41::longctx::PackedIndexQuery* __restrict__ iq_out,
    float* __restrict__ iw_out,
    int m_local
) {
    const size_t total = static_cast<size_t>(m_local) * kP15qIdxQRowU4;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* rx_u4 = reinterpret_cast<const uint4*>(a2a_rx);
    uint4* iq_u4 = reinterpret_cast<uint4*>(iq_out);
    uint4* iw_u4 = reinterpret_cast<uint4*>(iw_out);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t li  = idx / kP15qIdxQRowU4;
        const size_t col = idx - li * kP15qIdxQRowU4;
        const uint4 v = rx_u4[idx];
        if (col < kP15qIdxIqU4) {
            iq_u4[li * kP15qIdxIqU4 + col] = v;
        } else {
            iw_u4[li * 8u + (col - kP15qIdxIqU4)] = v;
        }
    }
}

__global__ void rt_p15q_idx_a2a_pack_topk_kernel(
    const int32_t* __restrict__ topk_in,   // [m_local, 512]
    const int32_t* __restrict__ topk_n_in, // [m_local]
    uint8_t* __restrict__ a2a_tx,          // [4 * q_rows, 2064]
    int m_local
) {
    const size_t total = static_cast<size_t>(m_local) * kP15qIdxTopkRowU4;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* tk_u4 = reinterpret_cast<const uint4*>(topk_in);
    uint4* tx_u4 = reinterpret_cast<uint4*>(a2a_tx);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t li  = idx / kP15qIdxTopkRowU4;
        const size_t col = idx - li * kP15qIdxTopkRowU4;
        if (col < 128u) {
            tx_u4[idx] = tk_u4[li * 128u + col];
        } else {
            tx_u4[idx] = make_uint4(static_cast<uint32_t>(topk_n_in[li]), 0u, 0u, 0u);
        }
    }
}

__global__ void rt_p15q_idx_a2a_unpack_topk_kernel(
    const uint8_t* __restrict__ a2a_rx,    // [4, q_rows, 2064]
    int32_t* __restrict__ topk_out,        // [m_sp, 512]
    int32_t* __restrict__ topk_n_out,      // [m_sp]
    int m_sp,
    int q_rows
) {
    const size_t total = static_cast<size_t>(m_sp) * kP15qIdxTopkRowU4;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* rx_u4 = reinterpret_cast<const uint4*>(a2a_rx);
    uint4* tk_u4 = reinterpret_cast<uint4*>(topk_out);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t j   = idx / kP15qIdxTopkRowU4;
        const size_t col = idx - j * kP15qIdxTopkRowU4;
        const size_t src = j & 3u;
        const size_t k   = j >> 2;
        const uint4 v = rx_u4[(src * static_cast<size_t>(q_rows) + k) * kP15qIdxTopkRowU4 + col];
        if (col < 128u) {
            tk_u4[j * 128u + col] = v;
        } else {
            topk_n_out[j] = static_cast<int32_t>(v.x);
        }
    }
}

// Pass 16E: Fused 1-kernel unperm of packed [4, m_sp_stride, 2064 B] AllGather topk+topk_n
// into global row-major `topk_out[M, 512]` and `topk_n_out[M]` (replaces 2 AGs + 2 unperms with 1+1!).
__global__ void rt_p15q_idx_ag_unperm_packed_topk_kernel(
    const uint8_t* __restrict__ ag_packed_all, // [4, m_sp_stride, 2064]
    int32_t* __restrict__ topk_out,            // [M, 512]
    int32_t* __restrict__ topk_n_out,          // [M]
    int M,
    int m_sp_stride
) {
    const size_t total  = static_cast<size_t>(M) * kP15qIdxTopkRowU4;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(ag_packed_all);
    uint4* tk_u4        = reinterpret_cast<uint4*>(topk_out);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t row = idx / kP15qIdxTopkRowU4;
        const size_t col = idx - row * kP15qIdxTopkRowU4;
        const size_t r   = row & 3u;
        const size_t li  = row >> 2;
        const uint4 v = src_u4[(r * static_cast<size_t>(m_sp_stride) + li) * kP15qIdxTopkRowU4 + col];
        if (col < 128u) {
            tk_u4[row * 128u + col] = v;
        } else {
            topk_n_out[row] = static_cast<int32_t>(v.x);
        }
    }
}

// Exact bit-for-bit device port of `ds41::Philox4x32::gumbel_f64` from ds41_sampler.hpp
__device__ __forceinline__ double dev_philox_gumbel_f64(uint64_t seed, uint64_t pos, uint32_t token_id) {
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    uint32_t c0 = token_id;
    uint32_t c1 = static_cast<uint32_t>(pos);
    uint32_t c2 = static_cast<uint32_t>(pos >> 32);
    uint32_t c3 = 0x44533431u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
        uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    uint64_t bits52 = ((static_cast<uint64_t>(c0) << 20) ^ (c1 & 0xFFFFFu)) & ((1ULL << 52) - 1ULL);
    constexpr double kInv2p52 = 1.0 / 4503599627370496.0;
    double u = (static_cast<double>(bits52) + 0.5) * kInv2p52;
    return -log(-log(u));
}

__device__ __forceinline__ int dev_float_to_ordered_int(float f) {
    int i = __float_as_int(f);
    return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float dev_ordered_int_to_float(int i) {
    return __int_as_float((i >= 0) ? i : (i ^ 0x7FFFFFFF));
}

// 100% BIT-EXACT Philox4x32 Gumbel-Max candidate update with warp/CTA provable lower-bound pruning!
// Computes exact integer Philox4x32 + fast FP32 SFU [lb_f, ub_f] interval; raises a warp-wide
// provable lower bound `cur_lb` BEFORE ever invoking 1/64-rate FP64 `log`, pruning >99% of warps!
__device__ __forceinline__ void dev_philox_gumbel_f64_update_warp_pruned(
    bool active,
    uint64_t seed, uint64_t pos, uint32_t token_id,
    float logit_f, double inv_t_d, float inv_t_f,
    double gcouple_d, float gcouple_f,
    int* sm_cta_ord,
    double& best_s, int32_t& best_id
) {
    uint64_t bits52 = 0ULL;
    uint32_t hi24 = 0xFFFFFFu;
    float ub_f = 3.4e38f;
    float lb_f = -3.4e38f;
    bool can_prune = false;

    if (active) {
        uint32_t k0 = static_cast<uint32_t>(seed);
        uint32_t k1 = static_cast<uint32_t>(seed >> 32);
        uint32_t c0 = token_id;
        uint32_t c1 = static_cast<uint32_t>(pos);
        uint32_t c2 = static_cast<uint32_t>(pos >> 32);
        uint32_t c3 = 0x44533431u;
        #pragma unroll
        for (int r = 0; r < 10; ++r) {
            uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
            uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
            uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
            uint32_t lo0 = static_cast<uint32_t>(p0);
            uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
            uint32_t lo1 = static_cast<uint32_t>(p1);
            c0 = hi1 ^ c1 ^ k0;
            c1 = lo1;
            c2 = hi0 ^ c3 ^ k1;
            c3 = lo0;
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        bits52 = ((static_cast<uint64_t>(c0) << 20) ^ (c1 & 0xFFFFFu)) & ((1ULL << 52) - 1ULL);
        hi24 = static_cast<uint32_t>(bits52 >> 28);
        if (isfinite(logit_f) && hi24 < 0xFF0000u) {
            const float u_hi = static_cast<float>(hi24 + 1u) * (1.0f / 16777216.0f);
            const float g_ub = -__logf(-__logf(u_hi)) + 0.05f;
            const float term = logit_f * inv_t_f;
            const float g_term = gcouple_f * g_ub;
            ub_f = term + g_term + 1e-4f * (fabsf(term) + fabsf(g_term)) + 0.05f;
            can_prune = true;
            if (hi24 > 0u) {
                const float u_lo = static_cast<float>(hi24) * (1.0f / 16777216.0f);
                const float g_lb = -__logf(-__logf(u_lo)) - 0.05f;
                const float g_term_lo = gcouple_f * g_lb;
                lb_f = term + g_term_lo - 1e-4f * (fabsf(term) + fabsf(g_term_lo)) - 0.05f;
            }
        }
    }

    // Warp-wide max of provable lower bound lb_f (5 shuffles, zero FP64!)
    float warp_lb = lb_f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        warp_lb = fmaxf(warp_lb, __shfl_xor_sync(0xFFFFFFFFu, warp_lb, off));
    }
    int cur_ord = *sm_cta_ord;
    if ((threadIdx.x & 31) == 0 && warp_lb > dev_ordered_int_to_float(cur_ord)) {
        atomicMax(sm_cta_ord, dev_float_to_ordered_int(warp_lb));
    }
    const float cur_lb = fmaxf(warp_lb, dev_ordered_int_to_float(cur_ord));

    if (!active) return;
    if (can_prune && ub_f < cur_lb) return;

    // Exact IEEE-754 FP64 evaluation (only ~1% of rows survive!)
    constexpr double kInv2p52 = 1.0 / 4503599627370496.0;
    const double u = (static_cast<double>(bits52) + 0.5) * kInv2p52;
    const double l = isfinite(logit_f) ? static_cast<double>(logit_f) : -1e300;
    const double g = -log(-log(u));
    const double sc_val = (gcouple_d == 1.0) ? fma(l, inv_t_d, g) : (l * inv_t_d + gcouple_d * g);
    if (sc_val > best_s || (sc_val == best_s && static_cast<int32_t>(token_id) < best_id)) {
        best_s = sc_val;
        best_id = static_cast<int32_t>(token_id);
        const float exact_lo = __double2float_rd(sc_val);
        if (exact_lo > cur_lb) {
            atomicMax(sm_cta_ord, dev_float_to_ordered_int(exact_lo));
        }
    }
}

