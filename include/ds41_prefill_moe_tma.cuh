#pragma once
// ============================================================================
// ds41_prefill_moe_tma.cuh — Pass 18C: Blackwell sm_121a TMA 2D Prefill MoE
//   100% lossless (0-ULP bit-exact vs a4_opt/p16a W1W3 and p16b W2, BINV=1).
//
//   Hardware: GB10 sm_121a (48 SMs, 99 KiB max dynamic SMEM/CTA, 24 MiB L2,
//             no tcgen05/TMEM — uses hardware cp.async.bulk.tensor.2d +
//             mbarrier + warp-synchronous mma.sync.aligned.kind::mxf8f6f4).
//
//   Kernels:
//     1) W1W3 TMA-2D (`64x96x128`, 2-stage 1-sync u2, 192T = 6 warps, 42.6 KiB
//        SMEM -> TRUE 2 CTAs/SM, 0 stack frame, 0 spills):
//        - Per-expert CUtensorMap[384] (zero weight copy on PackVmmLoader!)
//          with early `prefetch.tensormap`, plus optional contiguous-stack
//          `__grid_constant__` fast path.
//        - Gathered X via `cp.async.cg.L2::evict_last` (6x L2 reuse across the
//          6 concurrent N-tiles in M-major `dim3(I/96, max_tiles * TILE_SPLIT)`).
//        - Full Hybrid Mode-1 / Mode-2 / Mode-3 / Raw UE8M0 scale decode with
//          16B vectorized bursts + hoisted registers.
//        - Coalesced `uint16_t` `st.global.L2::evict_first` SwiGLU+MXFP8 stores.
//        - Maps directly onto existing 128-row CSR tiles (`TILE_SPLIT=2`) with
//          zero extra tile-builder launch and zero extra buffers!
//        - Silicon-proven on spark-01 (cold-L2 64 MiB flush, M=16384):
//            Zipf Raw:      12.03 -> 10.81 ms/L (-1.21 ms/L vs p16a, -1.40 vs a4_opt)
//            Zipf HybridM1: 10.98 -> 10.23 ms/L (-0.75..-0.91 ms/L vs p16a, 113.4 TF)
//            Unif Raw:      10.85 ->  9.69 ms/L (-1.16 ms/L vs p16a, 119.7 TF)
//            Unif HybridM1: 10.28 ->  9.26 ms/L (-1.01 ms/L vs p16a, 125.3 TF)
//          -> DS41_PREFILL_MOE_TMA_W1W3 defaults ON (`1`) for M > 4096!
//
//     2) W2 TMA-2D (`128x256x128`, 2-stage unrolled-5, 512T, 72.3 KiB SMEM,
//        0 stack frame, 0 spills):
//        - Hardware TMA 2D for BOTH contiguous `act_fp8` (`__grid_constant__`
//          adaptive `box1=128/64` for `m_valid <= 64`, `SWIZZLE_128B`, `evict_first`)
//          AND `W2` (`SWIZZLE_64B`, `evict_first`, per-expert `d_w2_tmaps` or
//          contiguous-stack `__grid_constant__`).
//        - 100% feature parity with `rt_prefill_moe_w2_p16b_kernel<128,...>`:
//          DIRECT_TX_MODE=0/1/2 (Pass 16L CDFP-16!), INPLACE_DST, DISCARD_L2_ACC,
//          shared_in_band, shared_out, expert_ends, tok_sub_offset, c4_trim_off,
//          and Hybrid Mode-1/2/3/Raw `s2` scales.
//        - Silicon-proven on spark-01: beats `p16b<128>` by -0.21..-0.44 ms/L
//          (Zipf) and -0.30..-0.89 ms/L (Uniform) on contiguous stacked W2, and
//          ties `p16b<128>` within -0.05..+0.20 ms/L on non-contiguous per-expert
//          weights (where p16b already runs at 95% of GB10 LPDDR5X peak).
//          -> DS41_PREFILL_MOE_TMA_W2 defaults OFF (`0`, opt-in `=1`)!
// ============================================================================

#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"
#include "ds41_prefill_tma.cuh"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ds41::prefill_moe_tma {

// ============================================================================
// 1. Host-Compilable Dispatch Policy & Env Gates (unit-tested in test-host!)
// ============================================================================
inline constexpr int kMoeTmaW1W3MinMAuto = 4096; // Pass 22A GB10 real-weights receipt: Auto-ON for M >= 4096 (-2.0..-9.0 ms @ 4K/8K/16K; M<=3K stays on a4_opt/p16h)
inline constexpr int kMoeTmaW1W3MinMForce = 129; // When explicitly forced via DS41_PREFILL_MOE_TMA_W1W3=1
inline constexpr int kMoeTmaW2MinM = 129;

inline int parse_env_tristate(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return -1;
    return (std::atoi(v) != 0) ? 1 : 0;
}

inline int env_moe_tma_w1w3_mode() noexcept {
    static const int mode = parse_env_tristate("DS41_PREFILL_MOE_TMA_W1W3");
    return mode;
}

inline int env_moe_tma_w2_mode() noexcept {
    static const int mode = parse_env_tristate("DS41_PREFILL_MOE_TMA_W2");
    return mode;
}

// CSR stores logical token IDs across A and B. The two AG allocations are
// independent, so split at the real A count and restart B at its own row zero.
#ifdef __CUDACC__
__host__ __device__
#endif
inline const uint8_t* split_ag_row(const uint8_t* a, const uint8_t* b, int rid,
                                   int split_m, int row_stride) noexcept {
    const bool in_b = b && rid >= split_m;
    return (in_b ? b : a) + static_cast<size_t>(in_b ? rid - split_m : rid) * row_stride;
}

inline bool can_use_moe_tma_w1w3(
    int M,
    int H,
    int I_rank,
    bool has_tmaps,
    bool zipf_interleave,
    int env_mode,
    uintptr_t x_fp8_addr,
    uintptr_t x_scale_addr,
    int a4_m_tile
) noexcept {
    if (env_mode == 0) return false;
    if (!has_tmaps || zipf_interleave) return false;
    if (a4_m_tile != 64 && a4_m_tile != 128) return false;
    if (H < 128 || (H & 127) != 0) return false;
    if (I_rank < 96 || (I_rank % 96) != 0) return false;
    if ((x_fp8_addr & 15u) != 0u || (x_scale_addr & 15u) != 0u) return false;
    const int min_m = (env_mode > 0) ? kMoeTmaW1W3MinMForce : kMoeTmaW1W3MinMAuto;
    return M >= min_m;
}

inline bool can_use_moe_tma_w2(
    int M,
    int H,
    int I_rank,
    int a4_m_tile,
    bool has_tmaps,
    int env_mode,
    uintptr_t act_fp8_addr
) noexcept {
    // Default OFF (env_mode <= 0) on real non-contiguous packs; opt-in via DS41_PREFILL_MOE_TMA_W2=1.
    if (env_mode <= 0) return false;
    if (!has_tmaps) return false;
    if (a4_m_tile != 128) return false;
    if (M < kMoeTmaW2MinM) return false;
    if (I_rank != 576) return false;
    if (H < 256 || (H & 255) != 0) return false;
    if ((act_fp8_addr & 15u) != 0u) return false;
    return true;
}

inline bool check_contiguous_expert_stack(
    const uint8_t* const* ptrs,
    int num_experts,
    size_t expert_bytes
) noexcept {
    if (!ptrs || num_experts <= 0 || expert_bytes == 0u || ptrs[0] == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(ptrs[0]) & 15u) != 0u) return false;
    const uint8_t* base = ptrs[0];
    for (int e = 1; e < num_experts; ++e) {
        if (ptrs[e] != base + static_cast<size_t>(e) * expert_bytes) return false;
    }
    return true;
}

} // namespace ds41::prefill_moe_tma

#if defined(__CUDACC__)

#include "ds41_cdfp16_rs.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <vector>

namespace ds41::prefill_moe_tma {

static_assert(sizeof(CUtensorMap) == 128, "CUtensorMap must be 128 bytes");

// ============================================================================
// 2. Self-Contained Blackwell sm_121a Device Primitives
// ============================================================================
__device__ __forceinline__ void p18c_prefetch_tmap(const CUtensorMap* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(p));
#else
    (void)p;
#endif
}

__device__ __forceinline__ void p18c_tma_load_2d(
    void* smem_dst, const CUtensorMap* tmap, int c0, int c1, uint64_t* mbar
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t maddr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(saddr), "l"(tmap), "r"(c0), "r"(c1), "r"(maddr) : "memory");
#else
    (void)smem_dst; (void)tmap; (void)c0; (void)c1; (void)mbar;
#endif
}

__device__ __forceinline__ void p18c_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) { ds41::prim::cp_async_16b_hint(smem_ptr, gmem_ptr, pol); }

__device__ __forceinline__ void p18c_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void p18c_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void p18c_st_u16_pol(uint16_t* ptr, uint16_t v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.L2::cache_hint.u16 [%0], %1, %2;" :: "l"(ptr), "h"(v), "l"(pol));
#else
    *ptr = v; (void)pol;
#endif
}

__device__ __forceinline__ void p18c_st_u8_pol(uint8_t* ptr, uint8_t v, uint64_t pol) { ds41::prim::st_u8_pol(ptr, v, pol); }
__device__ __forceinline__ float4 p18c_ld_f4_cg_pol(const float4* ptr, uint64_t pol) { return ds41::prim::ld_f4_cg_pol(ptr, pol); }
__device__ __forceinline__ void p18c_st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) { ds41::prim::st_f4_cg_pol(ptr, v, pol); }

// Local variant: omits "memory" clobber (unlike p16b st_u2_cg_pol) for MoE TMA SASS parity.
__device__ __forceinline__ void p18c_st_u2_cg_pol(uint2* ptr, uint2 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cg.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol));
#else
    (void)pol; *ptr = v;
#endif
}

__device__ __forceinline__ uint32_t p18c_ld_acquire_gpu_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void p18c_st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void p18c_expand_8fp4_to_mxf8f6f4_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    const uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    const uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
}

template <uint16_t BID>
__device__ __forceinline__ void p18c_mma_m16n8k32_e4m3_e2m1_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},%14,{%15,%16},%17,{%18,%19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "h"(BID), "h"((uint16_t)0),
          "r"(sfb), "h"(BID), "h"((uint16_t)0));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ float p18c_exact1214_swiglu_rw(float ga, float ua, float rw) {
    float g_bf = __bfloat162float(__float2bfloat16(ga));
    float u_bf = __bfloat162float(__float2bfloat16(ua));
    g_bf = fminf(g_bf, ds41::kSwiGluLimit);
    u_bf = fmaxf(-ds41::kSwiGluLimit, fminf(u_bf, ds41::kSwiGluLimit));
    const float a = __fmul_rn(g_bf / (1.0f + expf(-g_bf)), u_bf);
    return __bfloat162float(__float2bfloat16(__fmul_rn(rw, a)));
}

__device__ __forceinline__ uint32_t p18c_sel4(int sub, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
    return (sub == 0) ? v0 : ((sub == 1) ? v1 : ((sub == 2) ? v2 : v3));
}

__device__ __forceinline__ uint32_t p18c_sel5(int idx, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, uint32_t v4) {
    return (idx == 0) ? v0 : ((idx == 1) ? v1 : ((idx == 2) ? v2 : ((idx == 3) ? v3 : v4)));
}

// ============================================================================
// 3. W1W3 TMA-2D Champion Kernel (`64x96x128`, 192T, 2 CTAs/SM, 0 spills!)
//    - TILE_SPLIT=2 splits existing 128-row CSR tiles into 2x 64-row CTAs
//      (zero extra tile-builder launch, preserves 128-row tiles for W2!).
//    - TILE_SPLIT=1 consumes 64-row CSR tiles directly.
//    - USE_GRID_CONST=false uses per-expert `d_w1_tmaps[e]`/`d_w3_tmaps[e]`.
//    - USE_GRID_CONST=true uses stacked `tmW1_all`/`tmW3_all`.
// ============================================================================
struct alignas(128) SmemMoeW1W3Tma64x96 {
    uint4 smA[2][64 * 8];      // 16 KiB (offset 0, 1024B-aligned)
    uint4 smB1[2][96 * 4];     // 12 KiB
    uint4 smB3[2][96 * 4];     // 12 KiB -> 40 KiB
    uint64_t mbar[2];
    uint32_t smSFA[2][64];
    uint32_t smSFB1[2][96];
    uint32_t smSFB3[2][96];
    int32_t  sm_rids[64];
    float    sm_rw[64];
}; // 43,648 B (42.6 KiB -> TRUE 2 CTAs/SM on GB10 99 KiB SMEM!)

template <int TILE_SPLIT, bool USE_GRID_CONST>
__global__ __launch_bounds__(192, 2)
void rt_prefill_moe_w1w3_tma_64x96_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float*   __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ tile_ei,
    const int32_t* __restrict__ tile_moff,
    const int32_t* __restrict__ d_num_tiles,
    const __grid_constant__ CUtensorMap tmW1_all,
    const __grid_constant__ CUtensorMap tmW3_all,
    const CUtensorMap* __restrict__ d_w1_tmaps,
    const uint8_t* const* __restrict__ w1_s_ptrs,
    const uint32_t* const* __restrict__ w1_o_ptrs,
    const CUtensorMap* __restrict__ d_w3_tmaps,
    const uint8_t* const* __restrict__ w3_s_ptrs,
    const uint32_t* const* __restrict__ w3_o_ptrs,
    uint8_t* __restrict__ act_fp8,
    uint8_t* __restrict__ act_scale,
    int H,
    int I_dim,
    const uint8_t* __restrict__ x_fp8_b = nullptr,
    int ag_split_m = 0,
    int ag_row_stride = 0
) {
    static_assert(TILE_SPLIT == 1 || TILE_SPLIT == 2, "TILE_SPLIT must be 1 or 2");
    constexpr int M_TILE = 64, N_TILE = 96, K_STEP = 128;
    constexpr uint32_t kTxBytes = 2u * static_cast<uint32_t>(N_TILE * (K_STEP / 2));

    const int raw_by  = static_cast<int>(blockIdx.y);
    const int tid_blk = (TILE_SPLIT == 2) ? (raw_by >> 1) : raw_by;
    const int half_m  = (TILE_SPLIT == 2) ? ((raw_by & 1) * M_TILE) : 0;
    if (tid_blk >= __ldg(d_num_tiles)) return;

    const int n0 = static_cast<int>(blockIdx.x) * N_TILE;
    if (n0 >= I_dim) return;

    const int ei      = __ldg(tile_ei + tid_blk);
    const int m_off   = __ldg(tile_moff + tid_blk) + half_m;
    const int e_start = __ldg(expert_offs + ei);
    const int e_cnt   = __ldg(expert_offs + ei + 1) - e_start;
    if (m_off >= e_cnt) return;

    const int m_valid = min(M_TILE, e_cnt - m_off);
    const int e       = __ldg(active_experts + ei);
    const int tid     = static_cast<int>(threadIdx.x);

    if constexpr (!USE_GRID_CONST) {
        if (tid == 0) {
            p18c_prefetch_tmap(d_w1_tmaps + e);
            p18c_prefetch_tmap(d_w3_tmaps + e);
        }
    }

    extern __shared__ __align__(128) uint8_t sm_raw[];
    auto& sm = *reinterpret_cast<SmemMoeW1W3Tma64x96*>(sm_raw);
    if (tid == 0) {
        ds41::prefill_tma::tma_mbar_init(&sm.mbar[0], 1u);
        ds41::prefill_tma::tma_mbar_init(&sm.mbar[1], 1u);
    }
    if (tid < M_TILE) {
        if (tid < m_valid) {
            sm.sm_rids[tid] = __ldg(expert_rows + e_start + m_off + tid);
            sm.sm_rw[tid]   = __ldg(pair_rw     + e_start + m_off + tid);
        } else {
            sm.sm_rids[tid] = -1;
            sm.sm_rw[tid]   = 0.0f;
        }
    }

    const int k_blks  = H >> 5;
    const int k_steps = H / K_STEP;
    const bool is_s1  = (tid < N_TILE);
    const int sc_local = is_s1 ? tid : (tid - N_TILE);
    const int sc_row   = n0 + sc_local;
    const uint8_t*  s_e = is_s1 ? w1_s_ptrs[e] : w3_s_ptrs[e];
    const uint32_t* o_e = is_s1 ? ((w1_o_ptrs != nullptr) ? w1_o_ptrs[e] : nullptr)
                                : ((w3_o_ptrs != nullptr) ? w3_o_ptrs[e] : nullptr);
    const uint8_t* sp_row = nullptr;
    bool sp_aligned16 = false;
    uint8_t mode_row = 0u, base_row = 0u;
    uint32_t hw0 = 0u, hw1 = 0u, hw2 = 0u, hw3 = 0u, hw4 = 0u;
    const bool preload_m1 = (k_blks == 160);
    auto ld_u32_ua = [](const uint8_t* p) -> uint32_t {
        return static_cast<uint32_t>(__ldg(p))
             | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
             | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
             | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
    };
    if (o_e == nullptr) {
        sp_row = s_e + static_cast<size_t>(sc_row) * k_blks;
        sp_aligned16 = ((reinterpret_cast<uintptr_t>(sp_row) & 15u) == 0u);
    } else {
        sp_row = s_e + __ldg(o_e + sc_row);
        mode_row = __ldg(sp_row);
        // Hybrid raw rows have a mode byte. A dense UE8M0 tensor does not.
        if (mode_row == 0u) ++sp_row;
        if (mode_row == 1u) {
            base_row = __ldg(sp_row + 1);
            if (preload_m1) {
                hw0 = ld_u32_ua(sp_row + 2);  hw1 = ld_u32_ua(sp_row + 6);
                hw2 = ld_u32_ua(sp_row + 10); hw3 = ld_u32_ua(sp_row + 14);
                hw4 = ld_u32_ua(sp_row + 18);
            }
        } else if (mode_row == 2u) {
            base_row = __ldg(sp_row + 1);
        }
    }
    __syncthreads();

    const int a_lim = m_valid * 8;
    const int32_t h_rid0 = (tid < a_lim)       ? sm.sm_rids[tid >> 3]         : -1;
    const int32_t h_rid1 = (tid + 192 < a_lim) ? sm.sm_rids[(tid + 192) >> 3] : -1;
    const int32_t h_rid2 = (tid + 384 < a_lim) ? sm.sm_rids[(tid + 384) >> 3] : -1;
    auto resolve_x_row = [&](int32_t rid) -> const uint8_t* {
        if (rid < 0) return nullptr;
        if (ag_row_stride > 0) {
            return split_ag_row(x_fp8, x_fp8_b, rid, ag_split_m, ag_row_stride);
        }
        return x_fp8 + static_cast<size_t>(rid) * static_cast<size_t>(H);
    };
    const uint8_t* const x_row_ptr0 = resolve_x_row(h_rid0);
    const uint8_t* const x_row_ptr1 = resolve_x_row(h_rid1);
    const uint8_t* const x_row_ptr2 = resolve_x_row(h_rid2);
    const uint8_t* x_sc_row_ptr = nullptr;
    if (tid < M_TILE) {
        const int rid = sm.sm_rids[tid];
        if (rid >= 0) {
            if (ag_row_stride > 0) {
                x_sc_row_ptr = resolve_x_row(rid) + H;
            } else {
                x_sc_row_ptr = x_scale + static_cast<size_t>(rid) * k_blks;
            }
        }
    }

    const int tm_row = USE_GRID_CONST ? (e * I_dim + n0) : n0;
    const CUtensorMap* tm1_ptr = USE_GRID_CONST ? &tmW1_all : (d_w1_tmaps + e);
    const CUtensorMap* tm3_ptr = USE_GRID_CONST ? &tmW3_all : (d_w3_tmaps + e);
    const uint64_t ef = ds41::prefill_tma::tma_evict_first_pol();
    const uint64_t el = ds41::prefill_tma::tma_evict_last_pol();
    // Evict single-use / final M-tile streaming MoE weights first so reused x_fp8 stays hot in L2.
    const uint64_t w_pol = (m_off + M_TILE < e_cnt) ? el : ef;
    uint32_t xb0 = 0x7F7F7F7Fu, xb1 = 0x7F7F7F7Fu, xb2 = 0x7F7F7F7Fu, xb3 = 0x7F7F7F7Fu;
    uint32_t sb0 = 0x7F7F7F7Fu, sb1 = 0x7F7F7F7Fu, sb2 = 0x7F7F7F7Fu, sb3 = 0x7F7F7F7Fu;

    auto issue_stage = [&](auto st_tag, int ks) {
        constexpr int st = decltype(st_tag)::value;
        const int k0 = ks * K_STEP, kb0 = ks * 4;
        if (tid == 0) {
            ds41::prefill_tma::tma_mbar_arrive_expect_tx(&sm.mbar[st], kTxBytes);
            if constexpr (USE_GRID_CONST) {
                ds41::prefill_tma::tma_load_2d_hint(&sm.smB1[st][0], &tmW1_all, k0 >> 1, tm_row, &sm.mbar[st], w_pol);
                ds41::prefill_tma::tma_load_2d_hint(&sm.smB3[st][0], &tmW3_all, k0 >> 1, tm_row, &sm.mbar[st], w_pol);
            } else {
                ds41::prefill_tma::tma_load_2d_hint(&sm.smB1[st][0], tm1_ptr, k0 >> 1, tm_row, &sm.mbar[st], w_pol);
                ds41::prefill_tma::tma_load_2d_hint(&sm.smB3[st][0], tm3_ptr, k0 >> 1, tm_row, &sm.mbar[st], w_pol);
            }
        }
        uint4* dstA = &sm.smA[st][0];
        const int r0 = tid >> 3, c0 = tid & 7;
        if (x_row_ptr0 != nullptr) p18c_cp_async_16b_pol(&dstA[r0 * 8 + (c0 ^ (r0 & 7))], x_row_ptr0 + k0 + c0 * 16, el);
        const int idx1 = tid + 192, r1 = idx1 >> 3, c1 = idx1 & 7;
        if (x_row_ptr1 != nullptr) p18c_cp_async_16b_pol(&dstA[r1 * 8 + (c1 ^ (r1 & 7))], x_row_ptr1 + k0 + c1 * 16, el);
        const int idx2 = tid + 384;
        if (idx2 < 512 && x_row_ptr2 != nullptr) {
            const int r2 = idx2 >> 3, c2 = idx2 & 7;
            p18c_cp_async_16b_pol(&dstA[r2 * 8 + (c2 ^ (r2 & 7))], x_row_ptr2 + k0 + c2 * 16, el);
        }
        p18c_cp_async_commit();

        const int sub = ks & 3;
        if (tid < M_TILE) {
            if (x_sc_row_ptr != nullptr) {
                const bool xsc_vec_ok =
                    ((reinterpret_cast<uintptr_t>(x_sc_row_ptr) & 15u) == 0u) &&
                    (((kb0 & ~15) + 16) <= k_blks);
                if (xsc_vec_ok) {
                    if (sub == 0) {
                        const uint4 v = __ldg(reinterpret_cast<const uint4*>(x_sc_row_ptr + kb0));
                        xb0 = v.x; xb1 = v.y; xb2 = v.z; xb3 = v.w;
                    }
                    sm.smSFA[st][tid] = p18c_sel4(sub, xb0, xb1, xb2, xb3);
                } else {
                    sm.smSFA[st][tid] = ld_u32_ua(x_sc_row_ptr + kb0);
                }
            } else {
                sm.smSFA[st][tid] = 0x7F7F7F7Fu;
            }
        }
        uint32_t pk = 0x7F7F7F7Fu;
        if (mode_row == 0u) {
            const uint8_t* p = sp_row + kb0;
            if (sp_aligned16 && ((kb0 & ~15) + 16 <= k_blks)) {
                if (sub == 0) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
                    sb0 = v.x; sb1 = v.y; sb2 = v.z; sb3 = v.w;
                }
                pk = p18c_sel4(sub, sb0, sb1, sb2, sb3);
            } else {
                pk = ld_u32_ua(p);
            }
        } else if (mode_row == 1u) {
            const uint32_t bits = preload_m1
                ? ((p18c_sel5(ks >> 3, hw0, hw1, hw2, hw3, hw4) >> ((ks & 7) * 4)) & 0xFu)
                : ((static_cast<uint32_t>(__ldg(sp_row + 2 + (ks >> 1))) >> ((ks & 1) * 4)) & 0xFu);
            pk = static_cast<uint32_t>(base_row + (bits & 1u))
               | (static_cast<uint32_t>(base_row + ((bits >> 1) & 1u)) << 8)
               | (static_cast<uint32_t>(base_row + ((bits >> 2) & 1u)) << 16)
               | (static_cast<uint32_t>(base_row + ((bits >> 3) & 1u)) << 24);
        } else if (mode_row == 2u) {
            const uint8_t bv = __ldg(sp_row + 2 + ks);
            pk = static_cast<uint32_t>(base_row + (bv & 3u))
               | (static_cast<uint32_t>(base_row + ((bv >> 2) & 3u)) << 8)
               | (static_cast<uint32_t>(base_row + ((bv >> 4) & 3u)) << 16)
               | (static_cast<uint32_t>(base_row + ((bv >> 6) & 3u)) << 24);
        } else {
            pk = ld_u32_ua(sp_row + 1 + kb0);
        }
        if (is_s1) sm.smSFB1[st][sc_local] = pk;
        else       sm.smSFB3[st][sc_local] = pk;
    };

    const int warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = (warp_id / 3) * 32, wn = (warp_id % 3) * 32;
    const int a_lane_r = (lane & 7) + ((lane & 8) ? 8 : 0), a_lane_c = (lane >> 4) & 1;
    const int m_sub_act = min(2, max(0, (m_valid - wm + 15) >> 4));
    const bool warp_active = (m_sub_act > 0);

    float g0[2][4], g1[2][4], g2[2][4], g3[2][4];
    float u0[2][4], u1[2][4], u2[2][4], u3[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            g0[mi][ni] = g1[mi][ni] = g2[mi][ni] = g3[mi][ni] = 0.0f;
            u0[mi][ni] = u1[mi][ni] = u2[mi][ni] = u3[mi][ni] = 0.0f;
        }
    }

    auto compute_st = [&](auto st_tag) {
        constexpr int st = decltype(st_tag)::value;
        if (!warp_active) return;
        const uint4* smA_c  = &sm.smA[st][0];
        const uint4* smB1_c = &sm.smB1[st][0];
        const uint4* smB3_c = &sm.smB3[st][0];
        uint32_t sfa_pk[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm + mi * 16 + g;
            sfa_pk[mi] = sm.smSFA[st][(t & 1) ? (r0 + 8) : r0];
        }
        uint32_t sfb1_pk[4], sfb3_pk[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            sfb1_pk[ni] = sm.smSFB1[st][wn + ni * 8 + g];
            sfb3_pk[ni] = sm.smSFB3[st][wn + ni * 8 + g];
        }
        auto compute_kb = [&](auto kb_tag) {
            constexpr int kb_in = decltype(kb_tag)::value;
            uint32_t b1_0[4], b1_1[4], b3_0[4], b3_1[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col = wn + ni * 8 + g, swb = kb_in ^ ((col >> 1) & 3);
                const uint8_t* p1 = reinterpret_cast<const uint8_t*>(&smB1_c[col * 4 + swb]);
                p18c_expand_8fp4_to_mxf8f6f4_b(
                    __byte_perm(static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p1 + t * 2)),
                                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p1 + 8 + t * 2)), 0x5410u),
                    b1_0[ni], b1_1[ni]);
                const uint8_t* p3 = reinterpret_cast<const uint8_t*>(&smB3_c[col * 4 + swb]);
                p18c_expand_8fp4_to_mxf8f6f4_b(
                    __byte_perm(static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p3 + t * 2)),
                                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p3 + 8 + t * 2)), 0x5410u),
                    b3_0[ni], b3_1[ni]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) if (mi < m_sub_act) {
                uint32_t a0, a1, a2, a3;
                const int ar = wm + mi * 16 + a_lane_r, ac = kb_in * 2 + a_lane_c;
                ds41::prefill_tma::tma_ldmatrix_x4(a0, a1, a2, a3, &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(
                        g0[mi][ni], g1[mi][ni], g2[mi][ni], g3[mi][ni],
                        a0, a1, a2, a3, b1_0[ni], b1_1[ni], sfa_pk[mi], sfb1_pk[ni]);
                    p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(
                        u0[mi][ni], u1[mi][ni], u2[mi][ni], u3[mi][ni],
                        a0, a1, a2, a3, b3_0[ni], b3_1[ni], sfa_pk[mi], sfb3_pk[ni]);
                }
            }
        };
        compute_kb(std::integral_constant<int, 0>{});
        compute_kb(std::integral_constant<int, 1>{});
        compute_kb(std::integral_constant<int, 2>{});
        compute_kb(std::integral_constant<int, 3>{});
    };

    issue_stage(std::integral_constant<int, 0>{}, 0);
    p18c_cp_async_wait0();
    ds41::prefill_tma::tma_mbar_wait(&sm.mbar[0], 0u);
    __syncthreads();
    uint32_t ph0 = 1u, ph1 = 0u;
    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ks += 2) {
        if (ks + 1 < k_steps) issue_stage(std::integral_constant<int, 1>{}, ks + 1);
        compute_st(std::integral_constant<int, 0>{});
        if (ks + 1 < k_steps) {
            p18c_cp_async_wait0();
            ds41::prefill_tma::tma_mbar_wait(&sm.mbar[1], ph1);
            ph1 ^= 1u;
            ds41::prefill_tma::tma_fence_proxy_async_shared();
            __syncthreads();
            if (ks + 2 < k_steps) issue_stage(std::integral_constant<int, 0>{}, ks + 2);
            compute_st(std::integral_constant<int, 1>{});
            if (ks + 2 < k_steps) {
                p18c_cp_async_wait0();
                ds41::prefill_tma::tma_mbar_wait(&sm.mbar[0], ph0);
                ph0 ^= 1u;
                ds41::prefill_tma::tma_fence_proxy_async_shared();
                __syncthreads();
            }
        }
    }

    const int pair_base = e_start + m_off;
    const int sc_col    = (n0 + wn) >> 5;
    const int sc_stride = I_dim >> 5;
    auto store_row = [&](int r, float (&v)[8], float am) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
        if (r >= m_valid) return;
        const uint8_t sc = ds41::prefill_tma::tma_ue8m0_from_amax_fp8(am);
        const float inv  = ds41::prefill_tma::tma_ue8m0_to_inv_float(sc);
        uint8_t* dst = act_fp8 + static_cast<size_t>(pair_base + r) * I_dim + n0 + wn;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint16_t p = ds41::prim::float2_to_fp8_e4m3x2_unclamped(
                v[ni * 2] * inv, v[ni * 2 + 1] * inv);
            p18c_st_u16_pol(reinterpret_cast<uint16_t*>(dst + ni * 8 + t * 2), p, ef);
        }
        if (t == 0) {
            p18c_st_u8_pol(act_scale + static_cast<size_t>(pair_base + r) * sc_stride + sc_col, sc, ef);
        }
    };

    if (warp_active) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) if (mi < m_sub_act) {
            const int r0 = wm + mi * 16 + g, r1 = r0 + 8;
            const float rw0 = (r0 < m_valid) ? sm.sm_rw[r0] : 0.0f;
            const float rw1 = (r1 < m_valid) ? sm.sm_rw[r1] : 0.0f;
            float v0[8], am0 = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                v0[ni * 2 + 0] = p18c_exact1214_swiglu_rw(g0[mi][ni], u0[mi][ni], rw0);
                v0[ni * 2 + 1] = p18c_exact1214_swiglu_rw(g1[mi][ni], u1[mi][ni], rw0);
                am0 = fmaxf(am0, fmaxf(fabsf(v0[ni * 2 + 0]), fabsf(v0[ni * 2 + 1])));
            }
            store_row(r0, v0, am0);
            float v1[8], am1 = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                v1[ni * 2 + 0] = p18c_exact1214_swiglu_rw(g2[mi][ni], u2[mi][ni], rw1);
                v1[ni * 2 + 1] = p18c_exact1214_swiglu_rw(g3[mi][ni], u3[mi][ni], rw1);
                am1 = fmaxf(am1, fmaxf(fabsf(v1[ni * 2 + 0]), fabsf(v1[ni * 2 + 1])));
            }
            store_row(r1, v1, am1);
        }
    }
}

// ============================================================================
// 4. W2 TMA-2D Kernel (`128x256x128`, 512T, 0 spills, 100% p16b parity!)
//    Full support for Direct-MR (`DIRECT_TX_MODE=0,1,2`), INPLACE_DST,
//    DISCARD_L2_ACC, shared_in_band, shared_out, expert_ends, tok_sub_offset,
//    c4_trim_off, Hybrid Mode-1/2/3/Raw `s2` scales, and adaptive box1=64/128!
// ============================================================================
struct alignas(128) SmemMoeW2Tma128 {
    union {
        uint4 stages[2][128 * 8 + 256 * 4]; // 64 KiB (offset 0, 1024B-aligned!)
        float smOut[64 * 256];              // 64 KiB
    } u;
    uint32_t smSFB[5][256];                 // 5120 B
    uint32_t smSFA[5][128];                 // 2560 B
    int32_t  sm_tok[128];                   // 512 B
    uint8_t  sm_slot[128];                  // 128 B
    uint64_t mbar[2];                       // 16 B
    float*   sm_tx_base;
    int      sm_self_rank;
    int      sm_tx_ok;
    int      sm_tile_id;
}; // 74,112 B (72.4 KiB <= 99 KiB)

template <bool INPLACE_DST, bool DIRECT_MR_TX, bool DISCARD_L2_ACC, int DIRECT_TX_MODE, bool USE_GRID_CONST>
__global__ __launch_bounds__(512, 1)
void rt_prefill_moe_w2_tma_128_kernel(
    const __grid_constant__ CUtensorMap tmapA128,
    const __grid_constant__ CUtensorMap tmapA64,
    const __grid_constant__ CUtensorMap tmapW2_stack,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ tile_ei,
    const int32_t* __restrict__ tile_moff,
    const int32_t* __restrict__ d_num_tiles,
    const CUtensorMap* __restrict__ w2_tmaps,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    const float* __restrict__ shared_out,
    float* __restrict__ out_fp32_band,
    uint32_t* __restrict__ ticket_band,
    float* __restrict__ moe_out_f32,
    uint32_t* __restrict__ work_ctr,
    int N,
    int nt256_start,
    int nt256_per_band,
    int dst_stride,
    int dst_col_base,
    bool shared_in_band,
    int forced_nt_group,
    const ds41::comm::GpuRingDevState* __restrict__ ring_ds,
    uint32_t tx_desc_idx,
    int q_rows,
    int split_m_a,
    int split_ma_sp,
    int split_mb_sp,
    uint64_t tx_peer_stride_bytes,
    uint64_t r1_codes_bytes,
    uint16_t* __restrict__ d_res16_plane,
    uint16_t* __restrict__ d_extra16_plane,
    const int32_t* __restrict__ expert_ends,
    int tok_sub_offset = 0,
    int m_est_override = 0,
    int c4_trim_off = -1,
    int shared_ext_limit_tok = 0
) {
    static_assert(!DIRECT_MR_TX || !INPLACE_DST,
                  "DIRECT_MR_TX requires INPLACE_DST=false");
    static_assert(DIRECT_TX_MODE == 0 || DIRECT_TX_MODE == 1 || DIRECT_TX_MODE == 2,
                  "DIRECT_TX_MODE must be 0, 1, or 2");
    static_assert(DIRECT_TX_MODE == 0 || DIRECT_MR_TX,
                  "DIRECT_TX_MODE > 0 requires DIRECT_MR_TX=true");

    constexpr int M_TILE = 128, N_TILE = 256, K_BLKS = 18;
    constexpr uint32_t kA128Bytes = 128u * 128u;
    constexpr uint32_t kA64Bytes  =  64u * 128u;
    constexpr uint32_t kBBytes    = 256u * 64u;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mw = warp_id >> 3, nw = warp_id & 7, wm = mw * 64, wn = nw * 32;

    const int n_tiles = *d_num_tiles;
    const int total_tiles = n_tiles * nt256_per_band;
    const int m_est = (m_est_override > 0)
        ? m_est_override
        : max(1, __ldg(expert_offs + ds41::kNumRoutedExperts) / ds41::kTopK);
    const int nt_group = (forced_nt_group > 0)
        ? min(nt256_per_band, forced_nt_group)
        : min(nt256_per_band, (m_est <= 2048) ? 5 : ((m_est <= 4096) ? 3 : ((m_est <= 8192) ? 2 : 1)));
    const int grp_tiles = n_tiles * nt_group;

    const uint64_t ef = ds41::prefill_tma::tma_evict_first_pol();
    const uint64_t el = ds41::prefill_tma::tma_evict_last_pol();

    extern __shared__ __align__(128) uint8_t dyn_sm[];
    auto& sm = *reinterpret_cast<SmemMoeW2Tma128*>(dyn_sm);
    if (tid == 0) {
        ds41::prefill_tma::tma_mbar_init(&sm.mbar[0], 1u);
        ds41::prefill_tma::tma_mbar_init(&sm.mbar[1], 1u);
        if constexpr (DIRECT_MR_TX) {
            if (ring_ds != nullptr) {
                const uint32_t di = tx_desc_idx % ds41::comm::kGpuDirectRingSlots;
                const ds41::comm::GpuRingDirectTxSlot& dslot = ring_ds->direct_tx_slot[di];
                sm.sm_tx_base   = dslot.tx_base;
                sm.sm_self_rank = static_cast<int>(dslot.self_rank);
                // P16L overlaps prior RX. Signal checks its sticky fault after the producer event.
                sm.sm_tx_ok = dslot.ok && sm.sm_tx_base && (DIRECT_TX_MODE != 0 || !ring_ds->fault_cached);
            } else {
                sm.sm_tx_base   = nullptr;
                sm.sm_self_rank = 0;
                sm.sm_tx_ok     = 0;
            }
        }
    }
    __syncthreads();

    if constexpr (!DIRECT_MR_TX) {
        (void)ring_ds; (void)tx_desc_idx; (void)q_rows;
        (void)split_m_a; (void)split_ma_sp; (void)split_mb_sp; (void)c4_trim_off;
    }
    if constexpr (DIRECT_TX_MODE == 0) {
        (void)tx_peer_stride_bytes; (void)r1_codes_bytes; (void)d_res16_plane; (void)d_extra16_plane;
    } else if constexpr (DIRECT_TX_MODE == 1) {
        (void)r1_codes_bytes; (void)d_res16_plane; (void)d_extra16_plane;
    }

    uint32_t ph0 = 0u, ph1 = 0u;
    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;

    while (true) {
        if (tid == 0) sm.sm_tile_id = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int tile_id = sm.sm_tile_id;
        if (tile_id >= total_tiles) break;

        const int g_idx      = tile_id / grp_tiles;
        const int rem        = tile_id - g_idx * grp_tiles;
        const int nt_base    = g_idx * nt_group;
        const int cur_grp    = min(nt_group, nt256_per_band - nt_base);
        const int wt         = rem / cur_grp;
        const int loc_in_grp = rem - wt * cur_grp;
        const int nt_loc     = nt_base + loc_in_grp;
        const int col_global = (nt256_start + nt_loc) * N_TILE;

        const int ei      = tile_ei[wt];
        const int m_off   = tile_moff[wt];
        const int e       = active_exp[ei];
        const int p0      = expert_offs[ei];
        const int m_cnt   = (expert_ends ? expert_ends[ei] : expert_offs[ei + 1]) - p0;
        const int m_valid = min(M_TILE, m_cnt - m_off);
        const int base_row  = p0 + m_off;
        const int stack_row = e * N + col_global;
        const bool use64 = (m_valid <= 64);
        const uint32_t tx_bytes = (use64 ? kA64Bytes : kA128Bytes) + kBBytes;

        if constexpr (!USE_GRID_CONST) {
            if (tid == 0) p18c_prefetch_tmap(w2_tmaps + e);
        }

        auto issue_st = [&](auto st_tag, int ks_step) {
            constexpr int st = decltype(st_tag)::value;
            if (tid == 0) {
                uint4* smA_st = &sm.u.stages[st][0];
                uint4* smB_st = smA_st + M_TILE * 8;
                ds41::prefill_tma::tma_mbar_arrive_expect_tx(&sm.mbar[st], tx_bytes);
                if (use64) ds41::prefill_tma::tma_load_2d_hint(smA_st, &tmapA64,  ks_step * 128, base_row, &sm.mbar[st], ef);
                else       ds41::prefill_tma::tma_load_2d_hint(smA_st, &tmapA128, ks_step * 128, base_row, &sm.mbar[st], ef);
                if constexpr (USE_GRID_CONST) {
                    ds41::prefill_tma::tma_load_2d_hint(smB_st, &tmapW2_stack, ks_step * 64, stack_row, &sm.mbar[st], ef);
                } else {
                    ds41::prefill_tma::tma_load_2d_hint(smB_st, w2_tmaps + e, ks_step * 64, col_global, &sm.mbar[st], ef);
                }
            }
        };
        issue_st(std::integral_constant<int, 0>{}, 0);

        if (tid < m_valid) {
            sm.sm_tok[tid]  = __ldg(expert_rows + base_row + tid) - tok_sub_offset;
            sm.sm_slot[tid] = __ldg(pair_slot   + base_row + tid);
        }
        if (tid < N_TILE) {
            const uint8_t*  s2_e = s2_ptrs[e];
            const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;
            const int sc_col = col_global + tid;
            const uint8_t* sp2_row;
            uint8_t mode2_row;
            if (o2_e == nullptr) {
                sp2_row   = s2_e + static_cast<size_t>(sc_col) * K_BLKS;
                mode2_row = 255u;
            } else {
                sp2_row   = s2_e + __ldg(o2_e + sc_col);
                mode2_row = __ldg(sp2_row);
            }
            if (mode2_row == 1u) {
                const uint32_t b = __ldg(sp2_row + 1);
                const uint32_t bits_lo = static_cast<uint32_t>(__ldg(sp2_row + 2))
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 3)) << 8)
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 4)) << 16);
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint32_t bits = (bits_lo >> (ks * 4)) & 0x0Fu;
                    sm.smSFB[ks][tid] = (b + ((bits >> 0) & 1u))
                                      | ((b + ((bits >> 1) & 1u)) << 8)
                                      | (((ks < 4) ? (b + ((bits >> 2) & 1u)) : 127u) << 16)
                                      | (((ks < 4) ? (b + ((bits >> 3) & 1u)) : 127u) << 24);
                }
            } else if (mode2_row == 2u) {
                const uint32_t b = __ldg(sp2_row + 1);
                const uint32_t bits_lo = static_cast<uint32_t>(__ldg(sp2_row + 2))
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 3)) << 8)
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 4)) << 16)
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 5)) << 24);
                const uint32_t bits_hi = static_cast<uint32_t>(__ldg(sp2_row + 6));
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint32_t bv = (ks < 4) ? ((bits_lo >> (ks * 8)) & 0xFFu) : bits_hi;
                    sm.smSFB[ks][tid] = (b + ((bv >> 0) & 3u))
                                      | ((b + ((bv >> 2) & 3u)) << 8)
                                      | (((ks < 4) ? (b + ((bv >> 4) & 3u)) : 127u) << 16)
                                      | (((ks < 4) ? (b + ((bv >> 6) & 3u)) : 127u) << 24);
                }
            } else {
                const uint8_t* p0_s = (mode2_row == 255u) ? sp2_row : (sp2_row + 1);
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint8_t* p = p0_s + ks * 4;
                    sm.smSFB[ks][tid] = static_cast<uint32_t>(__ldg(p + 0))
                                      | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                                      | (((ks < 4) ? static_cast<uint32_t>(__ldg(p + 2)) : 127u) << 16)
                                      | (((ks < 4) ? static_cast<uint32_t>(__ldg(p + 3)) : 127u) << 24);
                }
            }
        } else if (tid >= 256 && tid < 384) {
            const int r = tid - 256;
            if (r < m_valid) {
                const uint8_t* p0_a = act_scale + static_cast<size_t>(base_row + r) * K_BLKS;
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint8_t* p = p0_a + ks * 4;
                    const uint32_t lo16 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)));
                    const uint32_t hi16 = (ks < 4) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + 2))) : 0x7F7Fu;
                    sm.smSFA[ks][r] = lo16 | (hi16 << 16);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) sm.smSFA[ks][r] = 0x7F7F7F7Fu;
            }
        }

        float d0[4][4], d1[4][4], d2[4][4], d3[4][4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;
        }
        const int m_sub_act = min(4, max(0, (m_valid - wm + 15) >> 4));
        const bool warp_active = (m_sub_act > 0);

        auto compute_st = [&](auto st_tag, auto ks_tag) {
            constexpr int st = decltype(st_tag)::value, ks = decltype(ks_tag)::value;
            if (!warp_active) return;
            const uint4* smA_c = &sm.u.stages[st][0];
            const uint4* smB_c = smA_c + 128 * 8;
            uint32_t sfb_pk[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) sfb_pk[ni] = sm.smSFB[ks][wn + ni * 8 + g];
            auto compute_kb = [&](auto kb_tag) {
                constexpr int kb_in = decltype(kb_tag)::value;
                uint32_t b0[4], b1[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int col = wn + ni * 8 + g, swb = kb_in ^ ((col >> 1) & 3);
                    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB_c[col * 4 + swb]);
                    p18c_expand_8fp4_to_mxf8f6f4_b(
                        __byte_perm(static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u),
                        b0[ni], b1[ni]);
                }
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) if (mi < m_sub_act) {
                    uint32_t a0, a1, a2, a3;
                    const int ar = wm + mi * 16 + a_lane_r, ac = kb_in * 2 + a_lane_c;
                    ds41::prefill_tma::tma_ldmatrix_x4(a0, a1, a2, a3, &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                    const int r0 = wm + mi * 16 + g;
                    const uint32_t sfa_pk = sm.smSFA[ks][(t & 1) ? (r0 + 8) : r0];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(
                            d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                            a0, a1, a2, a3, b0[ni], b1[ni], sfa_pk, sfb_pk[ni]);
                    }
                }
            };
            compute_kb(std::integral_constant<int, 0>{});
            compute_kb(std::integral_constant<int, 1>{});
            if constexpr (ks < 4) {
                compute_kb(std::integral_constant<int, 2>{});
                compute_kb(std::integral_constant<int, 3>{});
            }
        };

        ds41::prefill_tma::tma_mbar_wait(&sm.mbar[0], ph0); ph0 ^= 1u; __syncthreads();
        issue_st(std::integral_constant<int, 1>{}, 1);
        compute_st(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
        ds41::prefill_tma::tma_mbar_wait(&sm.mbar[1], ph1); ph1 ^= 1u;
        ds41::prefill_tma::tma_fence_proxy_async_shared(); __syncthreads();
        issue_st(std::integral_constant<int, 0>{}, 2);
        compute_st(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        ds41::prefill_tma::tma_mbar_wait(&sm.mbar[0], ph0); ph0 ^= 1u;
        ds41::prefill_tma::tma_fence_proxy_async_shared(); __syncthreads();
        issue_st(std::integral_constant<int, 1>{}, 3);
        compute_st(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
        ds41::prefill_tma::tma_mbar_wait(&sm.mbar[1], ph1); ph1 ^= 1u;
        ds41::prefill_tma::tma_fence_proxy_async_shared(); __syncthreads();
        issue_st(std::integral_constant<int, 0>{}, 4);
        compute_st(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{});
        ds41::prefill_tma::tma_mbar_wait(&sm.mbar[0], ph0); ph0 ^= 1u;
        ds41::prefill_tma::tma_fence_proxy_async_shared(); __syncthreads();
        compute_st(std::integral_constant<int, 0>{}, std::integral_constant<int, 4>{});
        __syncthreads();

        const int col_in_band = col_global - dst_col_base;
        const int cyc_stride  = nt_group * N_TILE;
        const int cyc_col     = loc_in_grp * N_TILE;
        const int tk_stride   = nt_group;
        const int tk_col      = loc_in_grp;
        const uint32_t tk_base = static_cast<uint32_t>(g_idx * 6);
        const bool is_last_g_loc = ((nt_loc + nt_group) >= nt256_per_band);

        for (int c_idx = 0; c_idx < 2; ++c_idx) {
            const int r_base = c_idx * 64;
            const int chunk_valid = min(64, max(0, m_valid - r_base));
            if (chunk_valid <= 0) break;

            if (mw == c_idx) {
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int lr0 = mi * 16 + g, lr1 = lr0 + 8;
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int lc = wn + ni * 8 + t * 2;
                        const int c4 = lc >> 2, sub = lc & 3;
                        if (lr0 < chunk_valid) {
                            *reinterpret_cast<float2*>(&sm.u.smOut[lr0 * N_TILE + (c4 ^ (lr0 & 7)) * 4 + sub]) =
                                make_float2(d0[mi][ni], d1[mi][ni]);
                        }
                        if (lr1 < chunk_valid) {
                            *reinterpret_cast<float2*>(&sm.u.smOut[lr1 * N_TILE + (c4 ^ (lr1 & 7)) * 4 + sub]) =
                                make_float2(d2[mi][ni], d3[mi][ni]);
                        }
                    }
                }
            }
            __syncthreads();

            uint32_t rem_mask = 0u;
            #pragma unroll
            for (int r_step = 0; r_step < 4; ++r_step) {
                if (warp_id + r_step * 16 < chunk_valid) rem_mask |= (1u << r_step);
            }
            int empty_sweeps = 0;
            while (rem_mask != 0u) {
                uint32_t rel_mask = 0u, s5_rel_mask = 0u;
                bool did_any = false;
                #pragma unroll
                for (int r_step = 0; r_step < 4; ++r_step) {
                    if ((rem_mask & (1u << r_step)) == 0u) continue;
                    const int lr = warp_id + r_step * 16;
                    const int tok = sm.sm_tok[r_base + lr];
                    const uint32_t slot = static_cast<uint32_t>(sm.sm_slot[r_base + lr]);
                    uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * tk_stride + tk_col;
                    int ready = 0;
                    if (lane == 0) ready = (p18c_ld_acquire_gpu_u32(tptr) == tk_base + slot) ? 1 : 0;
                    if (!__shfl_sync(0xFFFFFFFFu, ready, 0)) continue;
                    __syncwarp();

                    did_any = true;
                    rem_mask &= ~(1u << r_step);

                    const float4* row_f4 = reinterpret_cast<const float4*>(sm.u.smOut + lr * N_TILE);
                    float4 v0 = row_f4[lane ^ (lr & 7)];
                    float4 v1 = row_f4[(lane + 32) ^ (lr & 7)];

                    float4* acc_f32 = INPLACE_DST
                        ? reinterpret_cast<float4*>(moe_out_f32 + static_cast<size_t>(tok) * dst_stride + col_in_band)
                        : reinterpret_cast<float4*>(out_fp32_band + static_cast<size_t>(tok) * cyc_stride + cyc_col);

                    if (slot == 0u) {
                        rel_mask |= (1u << r_step);
                        const bool use_ext_sh =
                            (shared_out != nullptr) &&
                            (!shared_in_band || (shared_ext_limit_tok > 0 && tok < shared_ext_limit_tok));
                        const bool use_inl_sh = shared_in_band && !use_ext_sh;
                        if (use_inl_sh) {
                            const float4 s0 = p18c_ld_f4_cg_pol(acc_f32 + lane,      el);
                            const float4 s1 = p18c_ld_f4_cg_pol(acc_f32 + lane + 32, el);
                            v0.x = __fadd_rn(s0.x, v0.x); v0.y = __fadd_rn(s0.y, v0.y);
                            v0.z = __fadd_rn(s0.z, v0.z); v0.w = __fadd_rn(s0.w, v0.w);
                            v1.x = __fadd_rn(s1.x, v1.x); v1.y = __fadd_rn(s1.y, v1.y);
                            v1.z = __fadd_rn(s1.z, v1.z); v1.w = __fadd_rn(s1.w, v1.w);
                        } else if (use_ext_sh) {
                            const float4* sh_base = reinterpret_cast<const float4*>(
                                shared_out + static_cast<size_t>(tok) * N + col_global);
                            const float4 s0 = p18c_ld_f4_cg_pol(sh_base + lane,      ef);
                            const float4 s1 = p18c_ld_f4_cg_pol(sh_base + lane + 32, ef);
                            v0.x = __fadd_rn(s0.x, v0.x); v0.y = __fadd_rn(s0.y, v0.y);
                            v0.z = __fadd_rn(s0.z, v0.z); v0.w = __fadd_rn(s0.w, v0.w);
                            v1.x = __fadd_rn(s1.x, v1.x); v1.y = __fadd_rn(s1.y, v1.y);
                            v1.z = __fadd_rn(s1.z, v1.z); v1.w = __fadd_rn(s1.w, v1.w);
                        }
                        p18c_st_f4_cg_pol(acc_f32 + lane,      v0, el);
                        p18c_st_f4_cg_pol(acc_f32 + lane + 32, v1, el);
                    } else if (slot < 5u) {
                        rel_mask |= (1u << r_step);
                        float4 a0 = p18c_ld_f4_cg_pol(acc_f32 + lane,      el);
                        float4 a1 = p18c_ld_f4_cg_pol(acc_f32 + lane + 32, el);
                        a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                        a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                        a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                        a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                        p18c_st_f4_cg_pol(acc_f32 + lane,      a0, el);
                        p18c_st_f4_cg_pol(acc_f32 + lane + 32, a1, el);
                    } else {
                        float4 a0 = p18c_ld_f4_cg_pol(acc_f32 + lane,      is_last_g_loc ? ef : el);
                        float4 a1 = p18c_ld_f4_cg_pol(acc_f32 + lane + 32, is_last_g_loc ? ef : el);
                        a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                        a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                        a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                        a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);

                        if constexpr (DIRECT_MR_TX) {
                            const ds41::prefill_p16b::W2DirectMrTokenDest dest =
                                ds41::prefill_p16b::w2_direct_mr_map_token(
                                    tok, sm.sm_self_rank, q_rows, dst_stride, col_in_band,
                                    split_m_a, split_ma_sp, split_mb_sp, c4_trim_off);
                            if (dest.peer_k < 0) {
                                float4* loc_f4 = reinterpret_cast<float4*>(moe_out_f32 + dest.elem_off);
                                p18c_st_f4_cg_pol(loc_f4 + lane,      a0, ef);
                                p18c_st_f4_cg_pol(loc_f4 + lane + 32, a1, ef);
                            } else if (sm.sm_tx_ok) {
                                const size_t q_elems = static_cast<size_t>(q_rows) * static_cast<size_t>(dst_stride);
                                if constexpr (DIRECT_TX_MODE == 0) {
                                    float4* tx_f4 = reinterpret_cast<float4*>(
                                        sm.sm_tx_base + static_cast<size_t>(dest.peer_k) * q_elems + dest.elem_off);
                                    __stcg(tx_f4 + lane,      a0);
                                    __stcg(tx_f4 + lane + 32, a1);
                                } else if constexpr (DIRECT_TX_MODE == 1) {
                                    uint8_t* tx_p = reinterpret_cast<uint8_t*>(sm.sm_tx_base)
                                                  + static_cast<size_t>(dest.peer_k) * tx_peer_stride_bytes
                                                  + ds41::prefill_p16l::kP16lHeaderBytes;
                                    float4* tx_f4 = reinterpret_cast<float4*>(tx_p) + (dest.elem_off >> 2);
                                    __stcg(tx_f4 + lane,      a0);
                                    __stcg(tx_f4 + lane + 32, a1);
                                } else {
                                    uint8_t* tx_p = reinterpret_cast<uint8_t*>(sm.sm_tx_base)
                                                  + static_cast<size_t>(dest.peer_k) * tx_peer_stride_bytes
                                                  + ds41::prefill_p16l::kP16lHeaderBytes;
                                    uint2* tx_c2 = reinterpret_cast<uint2*>(tx_p) + (dest.elem_off >> 2);
                                    uint8_t* tx_em = tx_p + r1_codes_bytes + (dest.elem_off >> 5);
                                    const size_t peer_base_el = static_cast<size_t>(dest.peer_k) * q_elems + dest.elem_off;
                                    uint2* res_u2 = reinterpret_cast<uint2*>(d_res16_plane + peer_base_el);
                                    uint16_t* ext_u16 = d_extra16_plane + peer_base_el;

                                    auto enc_half = [&](const float4& v, int lane_off) -> uint32_t {
                                        const uint32_t u0 = __float_as_uint(v.x);
                                        const uint32_t u1 = __float_as_uint(v.y);
                                        const uint32_t u2 = __float_as_uint(v.z);
                                        const uint32_t u3 = __float_as_uint(v.w);
                                        const uint32_t ex0 = (u0 >> 23) & 0xFFu;
                                        const uint32_t ex1 = (u1 >> 23) & 0xFFu;
                                        const uint32_t ex2 = (u2 >> 23) & 0xFFu;
                                        const uint32_t ex3 = (u3 >> 23) & 0xFFu;
                                        uint32_t em = max(
                                            max((ex0 >= 1u && ex0 <= 254u) ? ex0 : 0u,
                                                (ex1 >= 1u && ex1 <= 254u) ? ex1 : 0u),
                                            max((ex2 >= 1u && ex2 <= 254u) ? ex2 : 0u,
                                                (ex3 >= 1u && ex3 <= 254u) ? ex3 : 0u));
                                        em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 1));
                                        em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 2));
                                        em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 4));
                                        const uint8_t em8 = static_cast<uint8_t>(em);

                                        const uint16_t c0 = ds41::cdfp16::encode_elem(u0, em8);
                                        const uint16_t c1 = ds41::cdfp16::encode_elem(u1, em8);
                                        const uint16_t c2 = ds41::cdfp16::encode_elem(u2, em8);
                                        const uint16_t c3 = ds41::cdfp16::encode_elem(u3, em8);
                                        const uint2 cpack = make_uint2(
                                            static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 16),
                                            static_cast<uint32_t>(c2) | (static_cast<uint32_t>(c3) << 16));
                                        __stcg(tx_c2 + lane_off, cpack);

                                        uint16_t r0, r1, r2, r3, e0, e1, e2, e3;
                                        const bool x0 = ds41::cdfp16::encode_tagged_res16(u0, c0, r0, e0);
                                        const bool x1 = ds41::cdfp16::encode_tagged_res16(u1, c1, r1, e1);
                                        const bool x2 = ds41::cdfp16::encode_tagged_res16(u2, c2, r2, e2);
                                        const bool x3 = ds41::cdfp16::encode_tagged_res16(u3, c3, r3, e3);
                                        const uint2 rpack = make_uint2(
                                            static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16),
                                            static_cast<uint32_t>(r2) | (static_cast<uint32_t>(r3) << 16));
                                        p18c_st_u2_cg_pol(res_u2 + lane_off, rpack, ef);
                                        if (x0 | x1 | x2 | x3) {
                                            const int bi = lane_off * 4;
                                            if (x0) ext_u16[bi + 0] = e0;
                                            if (x1) ext_u16[bi + 1] = e1;
                                            if (x2) ext_u16[bi + 2] = e2;
                                            if (x3) ext_u16[bi + 3] = e3;
                                        }
                                        return em;
                                    };

                                    const uint32_t em_lo = enc_half(a0, lane);
                                    const uint32_t em_hi = enc_half(a1, lane + 32);
                                    const uint32_t e0 = __shfl_sync(0xFFFFFFFFu, em_lo, 0);
                                    const uint32_t e1 = __shfl_sync(0xFFFFFFFFu, em_lo, 8);
                                    const uint32_t e2 = __shfl_sync(0xFFFFFFFFu, em_lo, 16);
                                    const uint32_t e3 = __shfl_sync(0xFFFFFFFFu, em_lo, 24);
                                    const uint32_t e4 = __shfl_sync(0xFFFFFFFFu, em_hi, 0);
                                    const uint32_t e5 = __shfl_sync(0xFFFFFFFFu, em_hi, 8);
                                    const uint32_t e6 = __shfl_sync(0xFFFFFFFFu, em_hi, 16);
                                    const uint32_t e7 = __shfl_sync(0xFFFFFFFFu, em_hi, 24);
                                    if (lane == 0) {
                                        const uint2 em_pack = make_uint2(
                                            e0 | (e1 << 8) | (e2 << 16) | (e3 << 24),
                                            e4 | (e5 << 8) | (e6 << 16) | (e7 << 24));
                                        __stcg(reinterpret_cast<uint2*>(tx_em), em_pack);
                                    }
                                }
                            }
                        } else {
                            float4* dst_f32 = reinterpret_cast<float4*>(
                                moe_out_f32 + static_cast<size_t>(tok) * dst_stride + col_in_band);
                            p18c_st_f4_cg_pol(dst_f32 + lane,      a0, ef);
                            p18c_st_f4_cg_pol(dst_f32 + lane + 32, a1, ef);
                        }

                        if constexpr (DISCARD_L2_ACC && !INPLACE_DST) {
                            if (is_last_g_loc) {
                                __syncwarp();
                                if (lane < 8) {
                                    ds41::prefill_p15o::p15o_discard_l2_128b(
                                        reinterpret_cast<uint8_t*>(acc_f32) + lane * 128);
                                }
                            }
                        }
                        if (is_last_g_loc) {
                            if (lane == 0) *tptr = 0u;
                        } else {
                            s5_rel_mask |= (1u << r_step);
                        }
                    }
                }
                if (rel_mask != 0u) {
                    __threadfence();
                    __syncwarp();
                    if (lane == 0) {
                        #pragma unroll
                        for (int r_step = 0; r_step < 4; ++r_step) {
                            if (rel_mask & (1u << r_step)) {
                                const int lr = warp_id + r_step * 16;
                                const uint32_t slot = static_cast<uint32_t>(sm.sm_slot[r_base + lr]);
                                uint32_t* tptr = ticket_band + static_cast<size_t>(sm.sm_tok[r_base + lr]) * tk_stride + tk_col;
                                p18c_st_release_gpu_u32(tptr, tk_base + slot + 1u);
                            }
                        }
                    }
                }
                if (s5_rel_mask != 0u) {
                    __syncwarp();
                    if (lane == 0) {
                        #pragma unroll
                        for (int r_step = 0; r_step < 4; ++r_step) {
                            if (s5_rel_mask & (1u << r_step)) {
                                const int lr = warp_id + r_step * 16;
                                uint32_t* tptr = ticket_band + static_cast<size_t>(sm.sm_tok[r_base + lr]) * tk_stride + tk_col;
                                p18c_st_release_gpu_u32(tptr, tk_base + 6u);
                            }
                        }
                    }
                }
                if (did_any) {
                    empty_sweeps = 0;
                } else {
                    ++empty_sweeps;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    if (empty_sweeps > 8) __nanosleep(64u);
                    else if (empty_sweeps > 2) __nanosleep(32u);
#endif
                }
            }
            ds41::prefill_tma::tma_fence_proxy_async_shared();
            __syncthreads();
        }
    }
}

// ============================================================================
// 5. Runtime Init, Descriptor Builder & Launch Helpers
// ============================================================================
inline void init_prefill_moe_tma_kernel_attributes() noexcept {
    constexpr int kW1W3Smem = static_cast<int>(sizeof(SmemMoeW1W3Tma64x96));
    constexpr int kW2Smem   = static_cast<int>(sizeof(SmemMoeW2Tma128));
    (void)cudaFuncSetAttribute(rt_prefill_moe_w1w3_tma_64x96_kernel<1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kW1W3Smem);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w1w3_tma_64x96_kernel<1, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kW1W3Smem);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w1w3_tma_64x96_kernel<2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kW1W3Smem);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w1w3_tma_64x96_kernel<2, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kW1W3Smem);

    auto reg_w2 = [](auto fn) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kW2Smem);
    };
    // Direct-MR TX (MODE=0, 1, 2) x DISCARD(false, true) x USE_GRID_CONST(false, true)
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, true, false, 0, false>);
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, true, true,  0, false>);
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, true, false, 0, true>);
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, true, true,  0, true>);
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, true, false, 1, false>);
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, true, true,  1, false>);
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, true, false, 1, true>);
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, true, true,  1, true>);
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, true, false, 2, false>);
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, true, true,  2, false>);
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, true, false, 2, true>);
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, true, true,  2, true>);
    // Non-Direct-MR (band out / inplace)
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, false, false, 0, false>);
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, false, true,  0, false>);
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, false, false, 0, true>);
    reg_w2(rt_prefill_moe_w2_tma_128_kernel<false, false, true,  0, true>);
}

inline bool encode_tma_2d_u8_raw(
    CUtensorMap& out_map,
    const void* global_ptr,
    uint64_t dim0_cols,
    uint64_t dim1_rows,
    uint64_t stride0_bytes,
    uint32_t box0_cols,
    uint32_t box1_rows,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2_promo
) noexcept {
    if (!global_ptr || dim0_cols == 0 || dim1_rows == 0) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(global_ptr);
    if ((addr & 15u) != 0u || (stride0_bytes & 15u) != 0u) return false;
    auto fn = ds41::prefill_tma::get_tma_encode_fn();
    if (!fn) return false;
    cuuint64_t gdim[2] = {dim0_cols, dim1_rows};
    cuuint64_t gstr[1] = {stride0_bytes};
    cuuint32_t bdim[2] = {box0_cols, box1_rows};
    cuuint32_t estr[2] = {1u, 1u};
    return fn(&out_map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(global_ptr),
              gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
              swizzle, l2_promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// K64 descriptors, one per expert, for ds41_prefill_w1w3_pipe.cuh. W1 and W3
// share one allocation, so a layer has both tables or none. cudaSuccess with
// null tables means that the caller keeps P24D: a weight cannot be encoded or
// there is no memory. Any other error is a real CUDA failure.
inline cudaError_t build_w1w3_pipe_maps(const std::vector<const uint8_t*>& w1, const std::vector<const uint8_t*>& w3,
                                        int H, int I_rank, std::vector<void*>& owned_gpu_allocs,
                                        const void*& out_w1, const void*& out_w3) {
    out_w1 = out_w3 = nullptr;
    const size_t n = w1.size();
    if (n == 0 || w3.size() != n) return cudaSuccess;
    std::vector<CUtensorMap> maps(2 * n);
    for (size_t e = 0; e < 2 * n; ++e)
        if (!encode_tma_2d_u8_raw(maps[e], e < n ? w1[e] : w3[e - n], static_cast<uint64_t>(H / 2),
                                  static_cast<uint64_t>(I_rank), static_cast<uint64_t>(H / 2), 32u, 96u,
                                  CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return cudaSuccess;
    CUtensorMap* d = nullptr;
    const size_t bytes = maps.size() * sizeof(CUtensorMap);
    cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&d), bytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError(); // or the next checked launch would report it
        return err == cudaErrorMemoryAllocation ? cudaSuccess : err;
    }
    err = cudaMemcpy(d, maps.data(), bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        (void)cudaFree(d);
        return err;
    }
    owned_gpu_allocs.push_back(d);
    out_w1 = d;
    out_w3 = d + n;
    return cudaSuccess;
}

inline bool build_expert_tma_tables(
    const std::vector<const uint8_t*>& h_w1,
    const std::vector<const uint8_t*>& h_w3,
    const std::vector<const uint8_t*>& h_w2,
    int H,
    int I_rank,
    std::vector<void*>& owned_gpu_allocs,
    const void*& out_d_w1_tmaps,
    const void*& out_d_w3_tmaps,
    const void*& out_d_w2_tmaps,
    uint8_t (&out_w1_stack_tmap)[128],
    uint8_t (&out_w3_stack_tmap)[128],
    uint8_t (&out_w2_stack_tmap)[128],
    bool& out_tma_w1w3_valid,
    bool& out_tma_w2_valid,
    bool& out_w1w3_stack_valid,
    bool& out_w2_stack_valid
) noexcept {
    out_d_w1_tmaps = out_d_w3_tmaps = out_d_w2_tmaps = nullptr;
    out_tma_w1w3_valid = out_tma_w2_valid = false;
    out_w1w3_stack_valid = out_w2_stack_valid = false;

    const int E = static_cast<int>(h_w1.size());
    if (E <= 0 || static_cast<int>(h_w3.size()) != E || static_cast<int>(h_w2.size()) != E) return true;
    if (!ds41::prefill_tma::get_tma_encode_fn()) return true;

    // 1) W1 & W3 per-expert CUtensorMap[E]: [I_rank, H/2] u8, box=(64B, 96), SWIZZLE_64B, L2_128B
    if ((H & 127) == 0 && (I_rank % 96) == 0 && ((H / 2) & 15) == 0) {
        std::vector<CUtensorMap> hm1(E), hm3(E);
        bool ok = true;
        for (int e = 0; e < E; ++e) {
            if (!encode_tma_2d_u8_raw(hm1[e], h_w1[e], static_cast<uint64_t>(H / 2), static_cast<uint64_t>(I_rank),
                                      static_cast<uint64_t>(H / 2), 64u, 96u,
                                      CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
                !encode_tma_2d_u8_raw(hm3[e], h_w3[e], static_cast<uint64_t>(H / 2), static_cast<uint64_t>(I_rank),
                                      static_cast<uint64_t>(H / 2), 64u, 96u,
                                      CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
                ok = false;
                break;
            }
        }
        if (ok) {
            CUtensorMap *d1 = nullptr, *d3 = nullptr;
            const size_t bytes = static_cast<size_t>(E) * sizeof(CUtensorMap);
            if (cudaMalloc(&d1, bytes) == cudaSuccess &&
                cudaMalloc(&d3, bytes) == cudaSuccess &&
                cudaMemcpy(d1, hm1.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                cudaMemcpy(d3, hm3.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                owned_gpu_allocs.push_back(d1);
                owned_gpu_allocs.push_back(d3);
                out_d_w1_tmaps = d1;
                out_d_w3_tmaps = d3;
                out_tma_w1w3_valid = true;

                const size_t w1_bytes = static_cast<size_t>(I_rank) * static_cast<size_t>(H / 2);
                if (check_contiguous_expert_stack(h_w1.data(), E, w1_bytes) &&
                    check_contiguous_expert_stack(h_w3.data(), E, w1_bytes)) {
                    CUtensorMap tm1{}, tm3{};
                    if (encode_tma_2d_u8_raw(tm1, h_w1[0], static_cast<uint64_t>(H / 2),
                                             static_cast<uint64_t>(E) * static_cast<uint64_t>(I_rank),
                                             static_cast<uint64_t>(H / 2), 64u, 96u,
                                             CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) &&
                        encode_tma_2d_u8_raw(tm3, h_w3[0], static_cast<uint64_t>(H / 2),
                                             static_cast<uint64_t>(E) * static_cast<uint64_t>(I_rank),
                                             static_cast<uint64_t>(H / 2), 64u, 96u,
                                             CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
                        std::memcpy(out_w1_stack_tmap, &tm1, sizeof(CUtensorMap));
                        std::memcpy(out_w3_stack_tmap, &tm3, sizeof(CUtensorMap));
                        out_w1w3_stack_valid = true;
                    }
                }
            } else {
                if (d1) cudaFree(d1);
                if (d3) cudaFree(d3);
            }
        }
    }

    // 2) W2 per-expert CUtensorMap[E]: [H, I_rank/2] u8, box=(64B, 256), SWIZZLE_64B, L2_NONE
    if ((H & 255) == 0 && I_rank == 576 && ((I_rank / 2) & 15) == 0) {
        std::vector<CUtensorMap> hm2(E);
        bool ok = true;
        for (int e = 0; e < E; ++e) {
            if (!encode_tma_2d_u8_raw(hm2[e], h_w2[e], static_cast<uint64_t>(I_rank / 2), static_cast<uint64_t>(H),
                                      static_cast<uint64_t>(I_rank / 2), 64u, 256u,
                                      CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE)) {
                ok = false;
                break;
            }
        }
        if (ok) {
            CUtensorMap* d2 = nullptr;
            const size_t bytes = static_cast<size_t>(E) * sizeof(CUtensorMap);
            if (cudaMalloc(&d2, bytes) == cudaSuccess &&
                cudaMemcpy(d2, hm2.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                owned_gpu_allocs.push_back(d2);
                out_d_w2_tmaps = d2;
                out_tma_w2_valid = true;

                const size_t w2_bytes = static_cast<size_t>(H) * static_cast<size_t>(I_rank / 2);
                if (check_contiguous_expert_stack(h_w2.data(), E, w2_bytes)) {
                    CUtensorMap tm2{};
                    if (encode_tma_2d_u8_raw(tm2, h_w2[0], static_cast<uint64_t>(I_rank / 2),
                                             static_cast<uint64_t>(E) * static_cast<uint64_t>(H),
                                             static_cast<uint64_t>(I_rank / 2), 64u, 256u,
                                             CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE)) {
                        std::memcpy(out_w2_stack_tmap, &tm2, sizeof(CUtensorMap));
                        out_w2_stack_valid = true;
                    }
                }
            } else {
                if (d2) cudaFree(d2);
            }
        }
    }
    return true;
}

inline void launch_prefill_moe_w1w3_tma(
    const uint8_t* x_fp8,
    const uint8_t* x_scale,
    const int32_t* expert_rows,
    const float*   pair_rw,
    const int32_t* expert_offs,
    const int32_t* active_experts,
    const int32_t* tile_ei,
    const int32_t* tile_moff,
    const int32_t* d_num_tiles,
    int max_tiles,
    int a4_m_tile,
    const void* d_w1_tmaps,
    const uint8_t* const* w1_s_ptrs,
    const uint32_t* const* w1_o_ptrs,
    const void* d_w3_tmaps,
    const uint8_t* const* w3_s_ptrs,
    const uint32_t* const* w3_o_ptrs,
    const uint8_t (&w1_stack_tmap_bytes)[128],
    const uint8_t (&w3_stack_tmap_bytes)[128],
    bool w1w3_stack_valid,
    uint8_t* act_fp8,
    uint8_t* act_scale,
    int H,
    int I_rank,
    cudaStream_t stream,
    const uint8_t* x_fp8_b = nullptr,
    int ag_split_m = 0,
    int ag_row_stride = 0
) noexcept {
    CUtensorMap tm1{}, tm3{};
    if (w1w3_stack_valid) {
        std::memcpy(&tm1, w1_stack_tmap_bytes, sizeof(CUtensorMap));
        std::memcpy(&tm3, w3_stack_tmap_bytes, sizeof(CUtensorMap));
    }
    const auto* tm1_dev = static_cast<const CUtensorMap*>(d_w1_tmaps);
    const auto* tm3_dev = static_cast<const CUtensorMap*>(d_w3_tmaps);
    const int n_tiles = I_rank / 96;
    constexpr size_t kSmem = sizeof(SmemMoeW1W3Tma64x96);
    if (a4_m_tile == 64) {
        dim3 grid(static_cast<unsigned int>(n_tiles), static_cast<unsigned int>(max_tiles));
        if (w1w3_stack_valid) {
            rt_prefill_moe_w1w3_tma_64x96_kernel<1, true><<<grid, 192, kSmem, stream>>>(
                x_fp8, x_scale, expert_rows, pair_rw, expert_offs, active_experts,
                tile_ei, tile_moff, d_num_tiles, tm1, tm3, tm1_dev, w1_s_ptrs, w1_o_ptrs,
                tm3_dev, w3_s_ptrs, w3_o_ptrs, act_fp8, act_scale, H, I_rank,
                x_fp8_b, ag_split_m, ag_row_stride);
        } else {
            rt_prefill_moe_w1w3_tma_64x96_kernel<1, false><<<grid, 192, kSmem, stream>>>(
                x_fp8, x_scale, expert_rows, pair_rw, expert_offs, active_experts,
                tile_ei, tile_moff, d_num_tiles, tm1, tm3, tm1_dev, w1_s_ptrs, w1_o_ptrs,
                tm3_dev, w3_s_ptrs, w3_o_ptrs, act_fp8, act_scale, H, I_rank,
                x_fp8_b, ag_split_m, ag_row_stride);
        }
    } else {
        dim3 grid(static_cast<unsigned int>(n_tiles), static_cast<unsigned int>(max_tiles * 2));
        if (w1w3_stack_valid) {
            rt_prefill_moe_w1w3_tma_64x96_kernel<2, true><<<grid, 192, kSmem, stream>>>(
                x_fp8, x_scale, expert_rows, pair_rw, expert_offs, active_experts,
                tile_ei, tile_moff, d_num_tiles, tm1, tm3, tm1_dev, w1_s_ptrs, w1_o_ptrs,
                tm3_dev, w3_s_ptrs, w3_o_ptrs, act_fp8, act_scale, H, I_rank,
                x_fp8_b, ag_split_m, ag_row_stride);
        } else {
            rt_prefill_moe_w1w3_tma_64x96_kernel<2, false><<<grid, 192, kSmem, stream>>>(
                x_fp8, x_scale, expert_rows, pair_rw, expert_offs, active_experts,
                tile_ei, tile_moff, d_num_tiles, tm1, tm3, tm1_dev, w1_s_ptrs, w1_o_ptrs,
                tm3_dev, w3_s_ptrs, w3_o_ptrs, act_fp8, act_scale, H, I_rank,
                x_fp8_b, ag_split_m, ag_row_stride);
        }
    }
}

template <bool INPLACE_DST, bool DIRECT_MR_TX, bool DISCARD_L2_ACC, int DIRECT_TX_MODE>
inline bool launch_prefill_moe_w2_tma(
    const uint8_t* act_fp8,
    const uint8_t* act_scale,
    size_t act_total_rows,
    const int32_t* expert_rows,
    const uint8_t* pair_slot,
    const int32_t* expert_offs,
    const int32_t* active_exp,
    const int32_t* tile_ei,
    const int32_t* tile_moff,
    const int32_t* d_num_tiles,
    const void* d_w2_tmaps,
    const uint8_t* const* s2_ptrs,
    const uint32_t* const* s2_offs,
    const uint8_t (&w2_stack_tmap_bytes)[128],
    bool w2_stack_valid,
    const float* shared_out,
    float* out_fp32_band,
    uint32_t* ticket_band,
    float* moe_out_f32,
    uint32_t* work_ctr,
    int grid_sm,
    int N,
    int nt256_start,
    int nt256_per_band,
    int dst_stride,
    int dst_col_base,
    bool shared_in_band,
    int forced_nt_group,
    const ds41::comm::GpuRingDevState* ring_ds,
    uint32_t tx_desc_idx,
    int q_rows,
    int split_m_a,
    int split_ma_sp,
    int split_mb_sp,
    uint64_t tx_peer_stride_bytes,
    uint64_t r1_codes_bytes,
    uint16_t* d_res16_plane,
    uint16_t* d_extra16_plane,
    const int32_t* expert_ends,
    int tok_sub_offset,
    int m_est_override,
    int c4_trim_off,
    cudaStream_t stream,
    int shared_ext_limit_tok = 0
) noexcept {
    CUtensorMap tmA128{}, tmA64{}, tmW2{};
    if (!ds41::prefill_tma::encode_tma_2d_u8_cached(
            tmA128, act_fp8, 576u, static_cast<uint64_t>(act_total_rows), 576u,
            128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE) ||
        !ds41::prefill_tma::encode_tma_2d_u8_cached(
            tmA64, act_fp8, 576u, static_cast<uint64_t>(act_total_rows), 576u,
            128u, 64u, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE)) {
        return false;
    }
    if (w2_stack_valid) {
        std::memcpy(&tmW2, w2_stack_tmap_bytes, sizeof(CUtensorMap));
    }
    const auto* w2_dev = static_cast<const CUtensorMap*>(d_w2_tmaps);
    constexpr size_t kSmem = sizeof(SmemMoeW2Tma128);
    if (w2_stack_valid) {
        rt_prefill_moe_w2_tma_128_kernel<INPLACE_DST, DIRECT_MR_TX, DISCARD_L2_ACC, DIRECT_TX_MODE, true>
            <<<grid_sm, 512, kSmem, stream>>>(
                tmA128, tmA64, tmW2, act_scale, expert_rows, pair_slot,
                expert_offs, active_exp, tile_ei, tile_moff, d_num_tiles,
                w2_dev, s2_ptrs, s2_offs, shared_out, out_fp32_band, ticket_band, moe_out_f32, work_ctr,
                N, nt256_start, nt256_per_band, dst_stride, dst_col_base, shared_in_band, forced_nt_group,
                ring_ds, tx_desc_idx, q_rows, split_m_a, split_ma_sp, split_mb_sp,
                tx_peer_stride_bytes, r1_codes_bytes, d_res16_plane, d_extra16_plane,
                expert_ends, tok_sub_offset, m_est_override, c4_trim_off, shared_ext_limit_tok);
    } else {
        rt_prefill_moe_w2_tma_128_kernel<INPLACE_DST, DIRECT_MR_TX, DISCARD_L2_ACC, DIRECT_TX_MODE, false>
            <<<grid_sm, 512, kSmem, stream>>>(
                tmA128, tmA64, tmW2, act_scale, expert_rows, pair_slot,
                expert_offs, active_exp, tile_ei, tile_moff, d_num_tiles,
                w2_dev, s2_ptrs, s2_offs, shared_out, out_fp32_band, ticket_band, moe_out_f32, work_ctr,
                N, nt256_start, nt256_per_band, dst_stride, dst_col_base, shared_in_band, forced_nt_group,
                ring_ds, tx_desc_idx, q_rows, split_m_a, split_ma_sp, split_mb_sp,
                tx_peer_stride_bytes, r1_codes_bytes, d_res16_plane, d_extra16_plane,
                expert_ends, tok_sub_offset, m_est_override, c4_trim_off, shared_ext_limit_tok);
    }
    return true;
}

} // namespace ds41::prefill_moe_tma

#endif // defined(__CUDACC__)
