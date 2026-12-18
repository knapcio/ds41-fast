#pragma once

// ============================================================================
// ds41_sharded_reads.cuh — Pass 8B TP4 Sharded Replicated Reads (0-ULP Exact!)
//
// Shards the 3 replicated decode FP8 weight projections across TP4 ranks on
// exact 32-row FP8 scale boundaries + 1 small GPU-polled Direct-MR Ring
// `ALLGATHER_BF16_1HOP`, eliminating ~570 MB/step of wasted DRAM reads with
// strictly 0 BIT DIFFS:
//   1. Engram `wkv` (`[25600, 6144]` -> `[6400, 6144]`/rank, L1 & L14, M<=96)
//   2. Attention `wq_a` (`[1280, 5120]` -> `[320, 5120]`/rank) +
//      `wkv` (`[512, 5120]` -> `[128, 5120]`/rank) across 40 layers (M<=32)
//   3. DSpark `mtp.0.main_proj` (`[5120, 15360]` -> `[1280, 15360]`/rank, M<=96)
//
// Isolated in a standalone header so integration with `src/ds41_tp4_runtime.cu`
// stays minimal and merge-friendly.
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#ifdef __CUDACC__
#include "ds41_cuda_primitives.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace ds41::sharded {

inline constexpr int kShardEngramWkvMaxM  = 128;
inline constexpr int kShardQkvDefaultMaxM = 128;
inline constexpr int kShardQkvHardMaxM    = 128;
inline constexpr int kShardMainProjMaxM   = 128;
inline constexpr int kShardScratchMaxM    = 128;

inline bool env_shard_flag(const char* name, bool default_on) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_on;
    return std::atoi(v) != 0;
}

inline bool env_shard_explicitly_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return (v && *v && std::atoi(v) != 0);
}

inline int env_shard_qkv_max_m() noexcept {
    int max_m = kShardQkvDefaultMaxM;
    if (const char* v = std::getenv("DS41_SHARD_QKV_MAX_M"); v && *v) {
        const int parsed = std::atoi(v);
        if (parsed >= 1) {
            max_m = std::min(parsed, kShardQkvHardMaxM);
        }
    }
    return max_m;
}

inline bool any_shard_explicitly_forced() noexcept {
    return env_shard_explicitly_on("DS41_SHARD_ENGRAM_WKV") ||
           env_shard_explicitly_on("DS41_SHARD_QKV") ||
           env_shard_explicitly_on("DS41_SHARD_MAIN_PROJ");
}

inline constexpr int shard_row_local(int rank, int world_size, int N) noexcept {
    if (world_size == 6 && N > 0 && (N % 32) == 0) {
        const int b32 = N / 32;
        const int q = b32 / 6;
        const int rem = b32 % 6;
        return ((rank < rem) ? (q + 1) : q) * 32;
    }
    return (world_size > 0) ? (N / world_size) : N;
}

inline constexpr int shard_row_offset(int rank, int world_size, int N) noexcept {
    if (world_size == 6 && N > 0 && (N % 32) == 0) {
        const int b32 = N / 32;
        const int q = b32 / 6;
        const int rem = b32 % 6;
        const int hi = (rank < rem) ? rank : rem;
        return (rank * q + hi) * 32;
    }
    return (world_size > 0) ? (rank * (N / world_size)) : 0;
}

inline constexpr int shard_row_wire_cols(int world_size, int N) noexcept {
    if (world_size == 6 && N > 0 && (N % 32) == 0) {
        const int b32 = N / 32;
        const int q = b32 / 6;
        const int rem = b32 % 6;
        return ((rem > 0) ? (q + 1) : q) * 32;
    }
    return (world_size > 0) ? (N / world_size) : N;
}

inline bool should_shard_engram_wkv(
    int world_size,
    int M,
    int N,
    bool has_allgather_bf16,
    bool ring_decode_ag_default,
    bool sp_active
) noexcept {
    const bool shape_valid = (world_size == 4)
        ? (N > 0 && (N % 128) == 0)
        : (world_size == 6 && N >= 192 && (N % 32) == 0);
    return shape_valid &&
           has_allgather_bf16 &&
           !sp_active &&
           M >= 1 && M <= kShardEngramWkvMaxM &&
           env_shard_flag("DS41_SHARD_ENGRAM_WKV", ring_decode_ag_default);
}

inline constexpr int shard_qkv_qr_local(int rank, int world_size, int qr_dim) noexcept {
    if (world_size == 6 && qr_dim == 1280) return (rank < 4) ? 224 : 192;
    return (world_size > 0) ? (qr_dim / world_size) : qr_dim;
}

inline constexpr int shard_qkv_qr_offset(int rank, int world_size, int qr_dim) noexcept {
    if (world_size == 6 && qr_dim == 1280) return (rank < 4) ? (rank * 224) : (896 + (rank - 4) * 192);
    return (world_size > 0) ? (rank * (qr_dim / world_size)) : 0;
}

inline constexpr int shard_qkv_kv_local(int rank, int world_size, int kv_dim) noexcept {
    if (world_size == 6 && kv_dim == 512) return (rank < 4) ? 96 : 64;
    return (world_size > 0) ? (kv_dim / world_size) : kv_dim;
}

inline constexpr int shard_qkv_kv_offset(int rank, int world_size, int kv_dim) noexcept {
    if (world_size == 6 && kv_dim == 512) return (rank < 4) ? (rank * 96) : (384 + (rank - 4) * 64);
    return (world_size > 0) ? (rank * (kv_dim / world_size)) : 0;
}

inline constexpr int shard_qkv_wire_cols(int world_size, int qr_dim, int kv_dim) noexcept {
    if (world_size == 6 && qr_dim == 1280 && kv_dim == 512) return 320;
    return (world_size > 0) ? ((qr_dim + kv_dim) / world_size) : (qr_dim + kv_dim);
}

inline bool should_shard_qkv(
    int world_size,
    int M,
    int qr_dim,
    int kv_dim,
    bool has_allgather_bf16,
    bool ring_decode_ag_default,
    bool sp_active
) noexcept {
    const bool w_ok = (world_size == 4 && qr_dim > 0 && (qr_dim % 128) == 0 && kv_dim > 0 && (kv_dim % 128) == 0) ||
                      (world_size == 6 && qr_dim == 1280 && kv_dim == 512);
    return w_ok &&
           has_allgather_bf16 &&
           !sp_active &&
           M >= 1 && M <= env_shard_qkv_max_m() &&
           env_shard_flag("DS41_SHARD_QKV", ring_decode_ag_default);
}

// Only suggest contiguous, complete row shards. A replicated weight
// view must include all shards even for rank zero.
struct RowSpan {
    size_t offset = 0;
    size_t bytes = 0;
};
inline constexpr RowSpan qkv_weight_span(int rank, int rows, int cols, int dim, int world_size = 4) noexcept {
    if (rank < 0 || rank >= world_size || dim <= 0 || rows < dim || cols != 5120)
        return {};
    if (world_size == 4) {
        if (dim % 128) return {};
        const size_t bytes = static_cast<size_t>(dim / 4) * cols;
        return {static_cast<size_t>(rank) * bytes, bytes};
    }
    if (world_size == 6 && (dim == 1280 || dim == 512)) {
        const int r_loc = (dim == 1280) ? shard_qkv_qr_local(rank, 6, 1280) : shard_qkv_kv_local(rank, 6, 512);
        const int r_off = (dim == 1280) ? shard_qkv_qr_offset(rank, 6, 1280) : shard_qkv_kv_offset(rank, 6, 512);
        return {static_cast<size_t>(r_off) * cols, static_cast<size_t>(r_loc) * cols};
    }
    return {};
}

inline bool should_shard_main_proj(
    int world_size,
    int count,
    int N,
    bool has_allgather_bf16,
    bool ring_decode_ag_default
) noexcept {
    const bool shape_valid = (world_size == 4)
        ? (N > 0 && (N % 128) == 0)
        : (world_size == 6 && N >= 192 && (N % 32) == 0);
    return shape_valid &&
           has_allgather_bf16 &&
           count >= 1 && count <= kShardMainProjMaxM &&
           env_shard_flag("DS41_SHARD_MAIN_PROJ", ring_decode_ag_default);
}

// Pass 41B. A wide weight load supplies two 16-byte matrix halves. Put
// them in separate 8-vector groups so each half-store spans all 32 banks.
// The row XOR also gives ldmatrix a distinct bank group for each row.
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr int dense_vector_col(int row, int col16, bool wide) noexcept {
    const int c = wide ? ((col16 & ~15) | ((col16 & 1) << 3) | ((col16 >> 1) & 7)) : col16;
    return c ^ (row & 7);
}

#ifdef __CUDACC__

namespace detail {

__device__ __forceinline__ uint64_t sh_evict_first_pol() { return ds41::prim::evict_first_pol(); }
__device__ __forceinline__ uint4 sh_ld_u4_pol(const uint4* ptr, uint64_t pol) { return ds41::prim::ld_u4_pol(ptr, pol); }

// Only called for full 32-byte blocks with an aligned base and stride.
// Note: SM121a (Blackwell consumer GB10) executes 128-bit ld.global.v4.u32;
// 256-bit v8.u32 is datacenter sm_100-only and traps with illegal instruction on sm_121a.
__device__ __forceinline__ void load_weight_pair(const uint8_t* src, uint4& lo, uint4& hi) {
    const auto* v = reinterpret_cast<const uint4*>(src);
    const uint64_t pol = sh_evict_first_pol();
    lo = sh_ld_u4_pol(v, pol);
    hi = sh_ld_u4_pol(v + 1, pol);
}

__device__ __forceinline__ void sh_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void sh_mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

} // namespace detail

// Pass 8B Fused Dual-Weight Sharded `wq_a + wkv` Blackwell MXFP8 Decode MMA Kernel:
//   Computes BOTH rank r's `wq_a` slice (`[M, qr_local=320]`) AND `wkv` slice (`[M, kv_local=128]`)
//   in ONE single kernel launch directly into packed TX buffer `[qr_local (M*320) ; kv_local (M*128)]`!
//   Eliminates the 16/48-SM under-utilization of standalone sharded `wkv` AND halves launch count
//   across all 40 layers (80 -> 40 launches/step)!
//   Uses the EXACT SAME ascending-K `mma.sync.m16n8k32.e4m3.e4m3` order -> strictly 0 BIT DIFFS!
template <int M_WARPS, int N_WARPS, int K_BLKS_STEP = 16>
static __global__ __launch_bounds__(M_WARPS * N_WARPS * 32, (M_WARPS * N_WARPS <= 4 ? 4 : 2))
void rt_fused_qkv_shard_mxfp8_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ Wq_fp8,
    const uint8_t* __restrict__ Wq_scale,
    const uint8_t* __restrict__ Wkv_fp8,
    const uint8_t* __restrict__ Wkv_scale,
    __nv_bfloat16* __restrict__ packed_tx,
    int M, int qr_local, int kv_local, int K,
    int qr_row_off, int kv_row_off
) {
    static_assert(K_BLKS_STEP == 8 || K_BLKS_STEP == 16);
    constexpr int M_TILE   = M_WARPS * 16;
    constexpr int N_TILE   = N_WARPS * 8;
    constexpr int K_U4     = K_BLKS_STEP * 2;
    constexpr int K_U4_SH  = (K_BLKS_STEP == 16) ? 5 : 4;
    constexpr int K_SC_SH  = (K_BLKS_STEP == 16) ? 4 : 3;
    constexpr int TOTAL_W  = M_WARPS * N_WARPS;
    constexpr int THREADS  = TOTAL_W * 32;
    constexpr int TOTAL_HW = TOTAL_W * 2;

    const int m_cta   = static_cast<int>(blockIdx.y) * M_TILE;
    const int n_glob  = static_cast<int>(blockIdx.x) * N_TILE;
    const int m_valid = min(M_TILE, max(0, M - m_cta));
    if (m_valid <= 0 || n_glob >= (qr_local + kv_local)) return;

    const bool is_kv      = (n_glob >= qr_local);
    const uint8_t* W_fp8  = is_kv ? Wkv_fp8  : Wq_fp8;
    const uint8_t* W_sc   = is_kv ? Wkv_scale : Wq_scale;
    const int w_row_off   = is_kv ? kv_row_off : qr_row_off;
    const int n_cta       = is_kv ? (n_glob - qr_local) : n_glob;
    const int N_cur       = is_kv ? kv_local : qr_local;
    __nv_bfloat16* C_base = is_kv
        ? (packed_tx + static_cast<size_t>(M) * static_cast<size_t>(qr_local))
        : packed_tx;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int mw      = warp_id / N_WARPS;
    const int nw      = warp_id % N_WARPS;
    const int lane    = tid & 31;
    const int my_hw   = tid >> 4;
    const int hl      = tid & 15;
    const int g       = lane >> 2;
    const int t       = lane & 3;

    const int k_blocks = K >> 5;
    const uint64_t ef  = detail::sh_evict_first_pol();

    __shared__ __align__(16) uint4   smA[M_TILE][K_U4];
    __shared__ __align__(16) uint4   smB[N_TILE][K_U4];
    __shared__               uint8_t smSFA[M_TILE][K_BLKS_STEP];
    __shared__               uint8_t smSFB[N_WARPS][K_BLKS_STEP];

    if (m_valid < M_TILE) {
        const int pad_u4 = (M_TILE - m_valid) * K_U4;
        for (int u = tid; u < pad_u4; u += THREADS) {
            smA[m_valid + (u >> K_U4_SH)][u & (K_U4 - 1)] = make_uint4(0u, 0u, 0u, 0u);
        }
        const int pad_sc = (M_TILE - m_valid) * K_BLKS_STEP;
        for (int u = tid; u < pad_sc; u += THREADS) {
            smSFA[m_valid + (u >> K_SC_SH)][u & (K_BLKS_STEP - 1)] = 127u;
        }
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int ar      = mw * 16 + (lane & 15);
    const int a_lc    = lane >> 4;
    const int r0_sc   = mw * 16 + g;
    const int sfa_row = (t & 1) ? (r0_sc + 8) : r0_sc;
    const int col_w   = nw * 8 + g;

    for (int kb0 = 0; kb0 < k_blocks; kb0 += K_BLKS_STEP) {
        const int rem    = min(K_BLKS_STEP, k_blocks - kb0);
        const int rem_u4 = rem * 2;

        const int tot_a_u4 = m_valid * rem_u4;
        for (int u = tid; u < tot_a_u4; u += THREADS) {
            const int r   = (rem == K_BLKS_STEP) ? (u >> K_U4_SH) : (u / rem_u4);
            const int c16 = (rem == K_BLKS_STEP) ? (u & (K_U4 - 1)) : (u - r * rem_u4);
            const uint4* src = reinterpret_cast<const uint4*>(
                A_fp8 + static_cast<size_t>(m_cta + r) * K + kb0 * 32);
            smA[r][c16 ^ (r & 7)] = __ldg(src + c16);
        }
        const int tot_a_sc = m_valid * rem;
        for (int u = tid; u < tot_a_sc; u += THREADS) {
            const int r = (rem == K_BLKS_STEP) ? (u >> K_SC_SH) : (u / rem);
            const int s = (rem == K_BLKS_STEP) ? (u & (K_BLKS_STEP - 1)) : (u - r * rem);
            smSFA[r][s] = __ldg(A_scale + static_cast<size_t>(m_cta + r) * k_blocks + kb0 + s);
        }

        if constexpr (K_BLKS_STEP == 16) {
            #pragma unroll
            for (int lr = my_hw; lr < N_TILE; lr += TOTAL_HW) {
                const int gn = n_cta + lr;
                const uint4* wsrc = (gn < N_cur)
                    ? reinterpret_cast<const uint4*>(W_fp8 + static_cast<size_t>(w_row_off + gn) * K + kb0 * 32)
                    : nullptr;
                const uint4 wv0 = (wsrc && hl < rem_u4)      ? detail::sh_ld_u4_pol(wsrc + hl, ef)      : make_uint4(0u, 0u, 0u, 0u);
                const uint4 wv1 = (wsrc && 16 + hl < rem_u4) ? detail::sh_ld_u4_pol(wsrc + 16 + hl, ef) : make_uint4(0u, 0u, 0u, 0u);
                if (hl < rem_u4)      smB[lr][hl ^ (lr & 7)]        = wv0;
                if (16 + hl < rem_u4) smB[lr][(16 + hl) ^ (lr & 7)] = wv1;
            }
        } else {
            if (hl < rem_u4) {
                #pragma unroll
                for (int lr = my_hw; lr < N_TILE; lr += TOTAL_HW) {
                    const int gn = n_cta + lr;
                    uint4 wv = make_uint4(0u, 0u, 0u, 0u);
                    if (gn < N_cur) {
                        const uint4* wsrc = reinterpret_cast<const uint4*>(
                            W_fp8 + static_cast<size_t>(w_row_off + gn) * K + kb0 * 32);
                        wv = detail::sh_ld_u4_pol(wsrc + hl, ef);
                    }
                    smB[lr][hl ^ (lr & 7)] = wv;
                }
            }
        }
        if (tid < N_WARPS * K_BLKS_STEP) {
            const int nb_w = tid >> K_SC_SH;
            const int ks_w = tid & (K_BLKS_STEP - 1);
            if (ks_w < rem) {
                const int gn0 = n_cta + nb_w * 8;
                const int ws_row = (w_row_off + gn0) >> 5;
                smSFB[nb_w][ks_w] = (gn0 < N_cur)
                    ? __ldg(W_sc + static_cast<size_t>(ws_row) * k_blocks + kb0 + ks_w)
                    : 127u;
            }
        }

        if constexpr (TOTAL_W > 1) __syncthreads(); else __syncwarp();

        if (rem == K_BLKS_STEP) {
            #pragma unroll 2
            for (int kb_in = 0; kb_in < K_BLKS_STEP; ++kb_in) {
                const uint32_t b0  = reinterpret_cast<const uint32_t*>(&smB[col_w][(kb_in * 2 + 0) ^ (col_w & 7)])[t];
                const uint32_t b1  = reinterpret_cast<const uint32_t*>(&smB[col_w][(kb_in * 2 + 1) ^ (col_w & 7)])[t];
                const uint32_t sfb = smSFB[nw][kb_in];
                uint32_t a0, a1, a2, a3;
                const int ac = kb_in * 2 + a_lc;
                detail::sh_ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                const uint32_t sfa = smSFA[sfa_row][kb_in];
                detail::sh_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        } else {
            for (int kb_in = 0; kb_in < rem; ++kb_in) {
                const uint32_t b0  = reinterpret_cast<const uint32_t*>(&smB[col_w][(kb_in * 2 + 0) ^ (col_w & 7)])[t];
                const uint32_t b1  = reinterpret_cast<const uint32_t*>(&smB[col_w][(kb_in * 2 + 1) ^ (col_w & 7)])[t];
                const uint32_t sfb = smSFB[nw][kb_in];
                uint32_t a0, a1, a2, a3;
                const int ac = kb_in * 2 + a_lc;
                detail::sh_ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                const uint32_t sfa = smSFA[sfa_row][kb_in];
                detail::sh_mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }

        if constexpr (TOTAL_W > 1) __syncthreads(); else __syncwarp();
    }

    const int c0  = n_cta + nw * 8 + t * 2;
    const int gr0 = m_cta + mw * 16 + g;
    const int gr1 = gr0 + 8;
    if (c0 + 1 < N_cur) {
        if (gr0 < M) {
            *reinterpret_cast<__nv_bfloat162*>(C_base + static_cast<size_t>(gr0) * N_cur + c0) =
                __floats2bfloat162_rn(d0, d1);
        }
        if (gr1 < M) {
            *reinterpret_cast<__nv_bfloat162*>(C_base + static_cast<size_t>(gr1) * N_cur + c0) =
                __floats2bfloat162_rn(d2, d3);
        }
    }
}

inline bool launch_fused_qkv_shard_mxfp8(
    const uint8_t* d_act_fp8,
    const uint8_t* d_act_scale,
    const uint8_t* wq_fp8,
    const uint8_t* wq_scale,
    const uint8_t* wkv_fp8,
    const uint8_t* wkv_scale,
    __nv_bfloat16* d_packed_tx,
    int M, int qr_local, int kv_local, int K,
    int qr_row_off, int kv_row_off,
    cudaStream_t stream
) {
    if (M <= 0 || M > 32 || (qr_local & 31) != 0 || (kv_local & 31) != 0 ||
        (K & 31) != 0 || (qr_row_off & 31) != 0 || (kv_row_off & 31) != 0 ||
        ((reinterpret_cast<uintptr_t>(wq_fp8) | reinterpret_cast<uintptr_t>(wkv_fp8)) & 15u) != 0u) {
        return false;
    }
    const int N_tot = qr_local + kv_local;
    if (M <= 8) {
        // Pass 8 fallback: 56 single-warp CTAs. Fused decode uses the P12 launcher.
        dim3 grid(N_tot / 8, 1);
        rt_fused_qkv_shard_mxfp8_kernel<1, 1, 16><<<grid, 32, 0, stream>>>(
            d_act_fp8, d_act_scale, wq_fp8, wq_scale, wkv_fp8, wkv_scale,
            d_packed_tx, M, qr_local, kv_local, K, qr_row_off, kv_row_off);
    } else if (M <= 16) {
        // 28 CTAs x 2 N-warps (64 threads/CTA -> 2x faster cooperative smA load, 2x less A traffic!)
        dim3 grid(N_tot / 16, 1);
        rt_fused_qkv_shard_mxfp8_kernel<1, 2, 16><<<grid, 64, 0, stream>>>(
            d_act_fp8, d_act_scale, wq_fp8, wq_scale, wkv_fp8, wkv_scale,
            d_packed_tx, M, qr_local, kv_local, K, qr_row_off, kv_row_off);
    } else {
        // M = 17..32: 28 CTAs x (2 M-warps x 2 N-warps = 128 threads/CTA -> 4x faster smA load!)
        dim3 grid(N_tot / 16, 1);
        rt_fused_qkv_shard_mxfp8_kernel<2, 2, 8><<<grid, 128, 0, stream>>>(
            d_act_fp8, d_act_scale, wq_fp8, wq_scale, wkv_fp8, wkv_scale,
            d_packed_tx, M, qr_local, kv_local, K, qr_row_off, kv_row_off);
    }
    return true;
}

// Packs separate `qr_local [M, qr_cols_local]` and `kv_local [M, kv_cols_local]`
// BF16 matrices into a single contiguous TX payload:
//   `packed_tx = [ qr_local (M * qr_cols_local) ; kv_local (M * kv_cols_local) ]`
// so ONE `ALLGATHER_BF16_1HOP` exchanges both `wq_a` and `wkv` shards together!
static __global__ void rt_pack_qkv_shard_bf16(
    const __nv_bfloat16* __restrict__ qr_local,
    const __nv_bfloat16* __restrict__ kv_local,
    __nv_bfloat16* __restrict__ packed_tx,
    int M,
    int qr_cols_local,
    int kv_cols_local
) {
    const size_t qr_elems = static_cast<size_t>(M) * static_cast<size_t>(qr_cols_local);
    const size_t kv_elems = static_cast<size_t>(M) * static_cast<size_t>(kv_cols_local);
    const size_t tid      = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride   = static_cast<size_t>(gridDim.x) * blockDim.x;

    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(qr_local) |
           reinterpret_cast<uintptr_t>(kv_local) |
           reinterpret_cast<uintptr_t>(packed_tx)) & 15u) == 0u) &&
        ((qr_elems & 7u) == 0u) && ((kv_elems & 7u) == 0u);

    if (aligned16) {
        const size_t qr_v = qr_elems >> 3;
        const size_t kv_v = kv_elems >> 3;
        const size_t tot_v = qr_v + kv_v;
        const uint4* __restrict__ qr4 = reinterpret_cast<const uint4*>(qr_local);
        const uint4* __restrict__ kv4 = reinterpret_cast<const uint4*>(kv_local);
        uint4* __restrict__ dst4      = reinterpret_cast<uint4*>(packed_tx);
        for (size_t i = tid; i < tot_v; i += stride) {
            dst4[i] = (i < qr_v) ? qr4[i] : kv4[i - qr_v];
        }
    } else {
        const size_t tot = qr_elems + kv_elems;
        for (size_t i = tid; i < tot; i += stride) {
            packed_tx[i] = (i < qr_elems) ? qr_local[i] : kv_local[i - qr_elems];
        }
    }
}

// Unpacks rank-major `[4, M * (qr_cols_local + kv_cols_local)]` BF16 AllGather output
// into row-major `qr_out [M, 4 * qr_cols_local]` and `kv_out [M, 4 * kv_cols_local]`.
// Strictly bit-exact 0-ULP byte copy; uses 128-bit `uint4` loads/stores when 16B aligned.
static __global__ void rt_unpack_qkv_ag_bf16(
    const __nv_bfloat16* __restrict__ ag_all,
    __nv_bfloat16* __restrict__ qr_out,
    __nv_bfloat16* __restrict__ kv_out,
    int M,
    int qr_cols_local,
    int kv_cols_local
) {
    const size_t m_sz         = static_cast<size_t>(M);
    const size_t qr_c         = static_cast<size_t>(qr_cols_local);
    const size_t kv_c         = static_cast<size_t>(kv_cols_local);
    const size_t qr_per_rank  = m_sz * qr_c;
    const size_t kv_per_rank  = m_sz * kv_c;
    const size_t rank_elems   = qr_per_rank + kv_per_rank;
    const size_t tid          = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride       = static_cast<size_t>(gridDim.x) * blockDim.x;

    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(ag_all) |
           reinterpret_cast<uintptr_t>(qr_out) |
           reinterpret_cast<uintptr_t>(kv_out)) & 15u) == 0u) &&
        ((qr_c & 7u) == 0u) && ((kv_c & 7u) == 0u);

    if (aligned16) {
        const size_t qr_cv      = qr_c >> 3;
        const size_t kv_cv      = kv_c >> 3;
        const size_t qr_rank_v  = m_sz * qr_cv;
        const size_t kv_rank_v  = m_sz * kv_cv;
        const size_t rank_v     = qr_rank_v + kv_rank_v;
        const size_t tot_qr_v   = 4u * qr_rank_v;
        const size_t tot_v      = 4u * rank_v;
        const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(ag_all);
        uint4* __restrict__ qd4        = reinterpret_cast<uint4*>(qr_out);
        uint4* __restrict__ kvd4       = reinterpret_cast<uint4*>(kv_out);
        for (size_t idx = tid; idx < tot_v; idx += stride) {
            if (idx < tot_qr_v) {
                const size_t r   = idx / qr_rank_v;
                const size_t rem = idx - r * qr_rank_v;
                const size_t m   = rem / qr_cv;
                const size_t v   = rem - m * qr_cv;
                qd4[m * (4u * qr_cv) + r * qr_cv + v] = src4[r * rank_v + m * qr_cv + v];
            } else {
                const size_t kidx = idx - tot_qr_v;
                const size_t r    = kidx / kv_rank_v;
                const size_t rem  = kidx - r * kv_rank_v;
                const size_t m    = rem / kv_cv;
                const size_t v    = rem - m * kv_cv;
                kvd4[m * (4u * kv_cv) + r * kv_cv + v] =
                    src4[r * rank_v + qr_rank_v + m * kv_cv + v];
            }
        }
    } else {
        const size_t tot_qr = 4u * qr_per_rank;
        const size_t tot    = 4u * rank_elems;
        for (size_t idx = tid; idx < tot; idx += stride) {
            if (idx < tot_qr) {
                const size_t r   = idx / qr_per_rank;
                const size_t rem = idx - r * qr_per_rank;
                const size_t m   = rem / qr_c;
                const size_t c   = rem - m * qr_c;
                qr_out[m * (4u * qr_c) + r * qr_c + c] = ag_all[r * rank_elems + m * qr_c + c];
            } else {
                const size_t kidx = idx - tot_qr;
                const size_t r    = kidx / kv_per_rank;
                const size_t rem  = kidx - r * kv_per_rank;
                const size_t m    = rem / kv_c;
                const size_t c    = rem - m * kv_c;
                kv_out[m * (4u * kv_c) + r * kv_c + c] =
                    ag_all[r * rank_elems + qr_per_rank + m * kv_c + c];
            }
        }
    }
}

// Unpacks rank-major `[4, M, cols_per_rank]` BF16 AllGather output into row-major
// `[M, 4 * cols_per_rank]` BF16 (`engram.wkv` `[M, 25600]`, `main_proj` `[count, 5120]`).
// Strictly bit-exact 0-ULP byte copy; uses 128-bit `uint4` loads/stores when 16B aligned.
static __global__ void rt_unpack_rowshard_bf16(
    const __nv_bfloat16* __restrict__ ag_all,
    __nv_bfloat16* __restrict__ out,
    int M,
    int cols_per_rank
) {
    const size_t m_sz    = static_cast<size_t>(M);
    const size_t cpr     = static_cast<size_t>(cols_per_rank);
    const size_t tid     = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride  = static_cast<size_t>(gridDim.x) * blockDim.x;

    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(ag_all) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u) &&
        ((cpr & 7u) == 0u);

    if (aligned16) {
        const size_t cpr_v  = cpr >> 3;
        const size_t row_v  = 4u * cpr_v;
        const size_t rank_v = m_sz * cpr_v;
        const size_t tot_v  = m_sz * row_v;
        const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(ag_all);
        uint4* __restrict__ dst4       = reinterpret_cast<uint4*>(out);
        for (size_t idx = tid; idx < tot_v; idx += stride) {
            const size_t m   = idx / row_v;
            const size_t rem = idx - m * row_v;
            const size_t r   = rem / cpr_v;
            const size_t v   = rem - r * cpr_v;
            dst4[idx] = src4[r * rank_v + m * cpr_v + v];
        }
    } else {
        const size_t row_full = 4u * cpr;
        const size_t rank_sz  = m_sz * cpr;
        const size_t tot      = m_sz * row_full;
        for (size_t idx = tid; idx < tot; idx += stride) {
            const size_t m   = idx / row_full;
            const size_t rem = idx - m * row_full;
            const size_t r   = rem / cpr;
            const size_t c   = rem - r * cpr;
            out[idx] = ag_all[r * rank_sz + m * cpr + c];
        }
    }
}

inline void launch_pack_qkv_shard_bf16(
    const __nv_bfloat16* qr_local,
    const __nv_bfloat16* kv_local,
    __nv_bfloat16* packed_tx,
    int M,
    int qr_cols_local,
    int kv_cols_local,
    cudaStream_t stream
) {
    if (M <= 0 || (qr_cols_local <= 0 && kv_cols_local <= 0)) return;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(qr_cols_local + kv_cols_local);
    const size_t work  = ((qr_cols_local & 7) == 0 && (kv_cols_local & 7) == 0) ? (total >> 3) : total;
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<size_t>(48u, std::max<size_t>(1u, (work + 255u) / 256u)));
    rt_pack_qkv_shard_bf16<<<blocks, 256, 0, stream>>>(
        qr_local, kv_local, packed_tx, M, qr_cols_local, kv_cols_local);
}

static __global__ void rt_unpack_qkv_ag_bf16_w6(
    const __nv_bfloat16* __restrict__ ag_all,
    __nv_bfloat16* __restrict__ qr_out,
    __nv_bfloat16* __restrict__ kv_out,
    int M
) {
    // TP6 uneven 32-aligned QKV layout inside wire_cols=320 per rank:
    //   r in 0..3: qr=[0..M*224), kv=[M*224..M*320)
    //   r in 4..5: qr=[0..M*192), kv=[M*192..M*256)
    const size_t m_sz = static_cast<size_t>(M);
    const size_t rank_stride_v = m_sz * 40u; // 320 / 8 = 40 uint4s per row
    const size_t qr_tot_v = m_sz * 160u;     // 1280 / 8
    const size_t tot_v    = m_sz * 224u;     // (1280 + 512) / 8
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(ag_all);
    uint4* __restrict__ qd4        = reinterpret_cast<uint4*>(qr_out);
    uint4* __restrict__ kvd4       = reinterpret_cast<uint4*>(kv_out);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < tot_v; idx += stride) {
        if (idx < qr_tot_v) {
            const size_t m  = idx / 160u;
            const size_t c8 = idx - m * 160u;
            if (c8 < 112u) {
                const size_t r = c8 / 28u;
                const size_t l = c8 - r * 28u;
                qd4[idx] = src4[r * rank_stride_v + m * 28u + l];
            } else {
                const size_t r = 4u + (c8 - 112u) / 24u;
                const size_t l = (c8 - 112u) % 24u;
                qd4[idx] = src4[r * rank_stride_v + m * 24u + l];
            }
        } else {
            const size_t kidx = idx - qr_tot_v;
            const size_t m    = kidx / 64u;
            const size_t c8   = kidx - m * 64u;
            if (c8 < 48u) {
                const size_t r = c8 / 12u;
                const size_t l = c8 - r * 12u;
                kvd4[kidx] = src4[r * rank_stride_v + m_sz * 28u + m * 12u + l];
            } else {
                const size_t r = 4u + ((c8 - 48u) >> 3);
                const size_t l = (c8 - 48u) & 7u;
                kvd4[kidx] = src4[r * rank_stride_v + m_sz * 24u + m * 8u + l];
            }
        }
    }
}

inline void launch_unpack_qkv_ag_bf16(
    const __nv_bfloat16* ag_all,
    __nv_bfloat16* qr_out,
    __nv_bfloat16* kv_out,
    int M,
    int qr_cols_local,
    int kv_cols_local,
    cudaStream_t stream,
    int world_size = 4
) {
    if (M <= 0 || (qr_cols_local <= 0 && kv_cols_local <= 0)) return;
    if (world_size == 6) {
        const size_t work = static_cast<size_t>(M) * 224u;
        const unsigned int blocks = static_cast<unsigned int>(
            std::min<size_t>(48u, std::max<size_t>(1u, (work + 255u) / 256u)));
        rt_unpack_qkv_ag_bf16_w6<<<blocks, 256, 0, stream>>>(ag_all, qr_out, kv_out, M);
        return;
    }
    const size_t total = 4u * static_cast<size_t>(M) * static_cast<size_t>(qr_cols_local + kv_cols_local);
    const size_t work  = ((qr_cols_local & 7) == 0 && (kv_cols_local & 7) == 0) ? (total >> 3) : total;
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<size_t>(48u, std::max<size_t>(1u, (work + 255u) / 256u)));
    rt_unpack_qkv_ag_bf16<<<blocks, 256, 0, stream>>>(
        ag_all, qr_out, kv_out, M, qr_cols_local, kv_cols_local);
}

static __global__ void rt_unpack_rowshard_bf16_w6(
    const __nv_bfloat16* __restrict__ ag_all,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N_full
) {
    // TP6 32-aligned uneven row-shard layout inside uniform wire_cols per rank:
    //   b32 = N_full / 32, q = b32 / 6, rem = b32 % 6
    //   ranks 0..rem-1: hi_cols = (q+1)*32, ranks rem..5: lo_cols = q*32
    //   wire_cols = (rem > 0) ? hi_cols : lo_cols (all multiples of 32 -> 8 BF16 = uint4 aligned).
    const size_t m_sz   = static_cast<size_t>(M);
    const size_t b32    = static_cast<size_t>(N_full >> 5);
    const size_t q32    = b32 / 6u;
    const size_t rem    = b32 % 6u;
    const size_t hi_v   = (q32 + 1u) * 4u; // uint4s per row for ranks < rem
    const size_t lo_v   = q32 * 4u;        // uint4s per row for ranks >= rem
    const size_t wire_v = (rem > 0u) ? hi_v : lo_v;
    const size_t rank_v = m_sz * wire_v;
    const size_t row_v  = static_cast<size_t>(N_full >> 3);
    const size_t split_v = rem * hi_v;
    const size_t tot_v  = m_sz * row_v;

    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(ag_all);
    uint4* __restrict__ dst4       = reinterpret_cast<uint4*>(out);
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < tot_v; idx += stride) {
        const size_t m = idx / row_v;
        const size_t v = idx - m * row_v;
        if (v < split_v) {
            const size_t r  = v / hi_v;
            const size_t lv = v - r * hi_v;
            dst4[idx] = src4[r * rank_v + m * hi_v + lv];
        } else {
            const size_t v2 = v - split_v;
            const size_t r  = rem + (v2 / lo_v);
            const size_t lv = v2 - (r - rem) * lo_v;
            dst4[idx] = src4[r * rank_v + m * lo_v + lv];
        }
    }
}

inline void launch_unpack_rowshard_bf16(
    const __nv_bfloat16* ag_all,
    __nv_bfloat16* out,
    int M,
    int cols_per_rank,
    cudaStream_t stream,
    int world_size = 4,
    int full_cols = 0
) {
    if (M <= 0 || (cols_per_rank <= 0 && full_cols <= 0)) return;
    if (world_size == 6 && full_cols > 0 && (full_cols % 32) == 0) {
        const size_t work = static_cast<size_t>(M) * static_cast<size_t>(full_cols >> 3);
        const unsigned int blocks = static_cast<unsigned int>(
            std::min<size_t>(48u, std::max<size_t>(1u, (work + 255u) / 256u)));
        rt_unpack_rowshard_bf16_w6<<<blocks, 256, 0, stream>>>(ag_all, out, M, full_cols);
        return;
    }
    const size_t total = 4u * static_cast<size_t>(M) * static_cast<size_t>(cols_per_rank);
    const size_t work  = ((cols_per_rank & 7) == 0) ? (total >> 3) : total;
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<size_t>(48u, std::max<size_t>(1u, (work + 255u) / 256u)));
    rt_unpack_rowshard_bf16<<<blocks, 256, 0, stream>>>(
        ag_all, out, M, cols_per_rank);
}

#endif // __CUDACC__

} // namespace ds41::sharded
