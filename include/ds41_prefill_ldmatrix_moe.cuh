#pragma once
// ============================================================================
// include/ds41_prefill_ldmatrix_moe.cuh — Pass 15L Blackwell GB10 (sm_121a)
//   Hardware `ldmatrix.b4x16_p64` + Wide `N_TILE=192` W1W3 + L2-Locked W2
//   Prefill MoE Kernels (Strictly 100% 0-ULP Bit-Exact!)
//
// Included inside `namespace ds41::runtime { namespace { ... } }` from
// `src/ds41_tp4_runtime.cu` (right after `ds41_prefill_mhc_opt.cuh`), or
// standalone inside `tests/bench_ldmatrix_moe.cu`.
//
// Silicon-verified `sm_121a` hardware findings (spark-01 GB10, CUDA 13.0.88):
//   1. `ldmatrix.sync.aligned.m8n16.x{1,2,4}.shared::cta.b8x16.b4x16_p64`
//      compiles to `LDSM.U4x16P64TO8.M816.{1,2,4}`:
//      - Requires 16-byte aligned SMEM addresses (`addr % 16 == 0`).
//      - Reads low 8 bytes (`bytes 0..7`, 16 packed FP4 nibbles) per 16B line
//        and skips high 8 bytes (`_p64` padding).
//      - Unpacks each 4-bit FP4 nibble into bits `[3:0]` of each 8-bit byte
//        (`0x0N`). Because `mma.kind::mxf8f6f4.m16n8k32.e4m3.e2m1` reads
//        `e2m1` from bits `[5:2]`, a single 1-cycle `r <<= 2` (zero cross-byte
//        carry since bits `[7:4] == 0`) produces a 0 / 65,536 bit-exact match
//        to `dev_expand_8fp4_to_mxf8f6f4_b` across all 16x16 FP4 pairs and all
//        32 warp lanes.
//   2. Pure SMEM-to-MMA inner-loop throughput on GB10 `sm_121a`:
//      `LDS.16+expand` = 215.3 TF vs `ldmatrix.b4x16_p64+shl2` = 211.3 TF
//      (both saturate ~99% of GB10's 215 TF Tensor Core roof!). Because
//      `b4x16_p64` doubles SMEM for B and requires `LDG.128.CG + STS.64`
//      instead of direct `cp.async.cg 16B` on un-repacked row-major weights,
//      we expose `USE_LDMAT` as a clean compile-time selector on both kernels.
//   3. Zero-spill `M_TILE=96, N_TILE=192, K_STEP=128` (`3x4` warps = 384T,
//      `167` regs, `0 B` stack, `0 B` spill) delivers 1.5x larger output tile
//      than `128x96` and 2x fewer scattered `x_fp8` gathers (`3` N-tiles vs `6`).
//      `M_TILE=64, N_TILE=192` (`2x6` warps = 384T) and `M_TILE=64, N_TILE=96`
//      (`2x3` warps = 192T, TRUE 2-CTA/SM) own exact 32-col MXFP8 blocks per
//      warp (ZERO epilogue `__syncthreads()`!).
//   4. L2-Locked `W2` (`rt_prefill_moe_w2_p15l_ldmat_kernel`) pairs batched
//      `fence.acq_rel.gpu` (replacing `__threadfence()`) with `Ds41W2L2PinScope`
//      targeting GB10's 18 MiB hardware Persisting L2 Cache window on the
//      contiguous cyclic `out_fp32_band` (`-1.07 ms/L` at M=16384), plus
//      `L2::evict_last` reuse of `act_fp8` across `nt_group` col-tiles and
//      optional fused `shared_out` on slot 0.
// ============================================================================

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

// ============================================================================
// 1. Hardware sm_121a Primitives (`ldmatrix.b4x16_p64`, `fence.acq_rel.gpu`,
//    `cp.async.ca 8B`, `ld.global.cg.v4.u32`)
// ============================================================================
[[maybe_unused]] __device__ __forceinline__ void dev_ldmatrix_b4x16_x1_mxfp4(
    uint32_t& b0, const void* smem_ptr_16b
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr_16b));
    asm volatile(
        "ldmatrix.sync.aligned.m8n16.x1.shared::cta.b8x16.b4x16_p64 {%0}, [%1];\n"
        : "=r"(b0) : "r"(addr));
    b0 <<= 2;
#else
    (void)b0; (void)smem_ptr_16b;
#endif
}

[[maybe_unused]] __device__ __forceinline__ void dev_ldmatrix_b4x16_x2_mxfp4(
    uint32_t& b0, uint32_t& b1, const void* smem_ptr_16b
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr_16b));
    asm volatile(
        "ldmatrix.sync.aligned.m8n16.x2.shared::cta.b8x16.b4x16_p64 {%0, %1}, [%2];\n"
        : "=r"(b0), "=r"(b1) : "r"(addr));
    b0 <<= 2;
    b1 <<= 2;
#else
    (void)b0; (void)b1; (void)smem_ptr_16b;
#endif
}

[[maybe_unused]] __device__ __forceinline__ void dev_ldmatrix_b4x16_x4_mxfp4(
    uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3, const void* smem_ptr_16b
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr_16b));
    asm volatile(
        "ldmatrix.sync.aligned.m8n16.x4.shared::cta.b8x16.b4x16_p64 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
    b0 <<= 2;
    b1 <<= 2;
    b2 <<= 2;
    b3 <<= 2;
#else
    (void)b0; (void)b1; (void)b2; (void)b3; (void)smem_ptr_16b;
#endif
}

[[maybe_unused]] __device__ __forceinline__ void dev_cp_async_8b_pol(
    void* smem_ptr, const void* gmem_ptr, uint64_t pol
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2;\n"
        :: "r"(addr), "l"(gmem_ptr), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint2*>(smem_ptr) = *reinterpret_cast<const uint2*>(gmem_ptr);
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint4 dev_ld_u4_cg_pol(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 v;
    asm volatile(
        "ld.global.cg.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

[[maybe_unused]] __device__ __forceinline__ void dev_fence_acq_rel_gpu() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
    __threadfence();
#endif
}

// ============================================================================
// 2. Host RAII Helper: Hardware Persisting L2 Cache Window for Cyclic W2 Band
//    GB10 provides 18 MiB hardware persisting L2 out of 24 MiB total L2.
//    Pinning the contiguous `out_fp32_band` (<= 16 MiB) prevents streaming W2
//    weights & act_fp8 from evicting slots 0..4 during ticket-ordered RMW.
// ============================================================================
struct Ds41W2L2PinScope {
    cudaStream_t stream_ = nullptr;
    bool active_ = false;

    Ds41W2L2PinScope() = default;

    Ds41W2L2PinScope(cudaStream_t stream, void* band_ptr, size_t band_bytes, int device = 0)
        : stream_(stream), active_(false) {
        if (!band_ptr || band_bytes == 0) return;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return;
        if (prop.persistingL2CacheMaxSize <= 0 || prop.accessPolicyMaxWindowSize <= 0) return;
        const size_t max_pin = static_cast<size_t>(prop.persistingL2CacheMaxSize);
        const size_t max_win = static_cast<size_t>(prop.accessPolicyMaxWindowSize);
        const size_t pin_bytes = (band_bytes < max_pin) ? band_bytes : max_pin;
        const size_t win_bytes = (band_bytes < max_win) ? band_bytes : max_win;
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes) != cudaSuccess) return;
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = band_ptr;
        attr.accessPolicyWindow.num_bytes = win_bytes;
        attr.accessPolicyWindow.hitRatio  = 1.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
            active_ = true;
        } else {
            (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
        }
    }

    ~Ds41W2L2PinScope() { release(); }

    void release() {
        if (!active_) return;
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        (void)cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr);
        (void)cudaCtxResetPersistingL2Cache();
        (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
        active_ = false;
    }

    Ds41W2L2PinScope(const Ds41W2L2PinScope&) = delete;
    Ds41W2L2PinScope& operator=(const Ds41W2L2PinScope&) = delete;
};

// ============================================================================
// 3. Pass 15L Prefill MoE W1+W3+SwiGLU+Quant Kernel
//    (`rt_prefill_moe_w1w3_p15l_ldmat_kernel`)
//
//    Supported tile configurations (all 0-ULP bit-exact to `a4_opt`):
//      - <96, 192, false>: 384T (3x4 warps, M_SUB=2, N_SUB=6, 167 regs, 0 spill,
//                          72 KB dyn SMEM -> 1.5x output tile, 2x less x_fp8!)
//      - <64, 192, false>: 384T (2x6 warps, M_SUB=2, N_SUB=4, 157 regs, 0 spill,
//                          64 KB dyn SMEM, ZERO epilogue sync!)
//      - <64, 192, true>:  384T (2x6 warps, hardware ldmatrix.b4x16_p64 + 1-stage
//                          reg-pipelined smB, 64 KB dyn SMEM, ZERO epilogue sync!)
//      - <64,  96, false>: 192T (2x3 warps, M_SUB=2, N_SUB=4, TRUE 2-CTA/SM,
//                          40 KB dyn SMEM, ZERO epilogue sync!)
//      - <128, 96, false>: 384T (2x6 warps, M_SUB=4, N_SUB=2, 56 KB dyn SMEM)
//      - <128, 96, true>:  384T (2x6 warps, hardware ldmatrix.b4x16_p64 + 2-stage
//                          overlapped LDG.128.CG, 80 KB dyn SMEM, 0 spill!)
//      - <32,  96, false>:  96T (1x3 warps, M_SUB=2, N_SUB=4, TRUE 2-CTA/SM,
//                          32 KB dyn SMEM, ZERO epilogue sync!)
// ============================================================================
template <int M_TILE, int N_TILE>
__host__ __device__ constexpr int ds41_w1w3_p15l_m_warps() {
    if constexpr (M_TILE == 32) return 1;
    else if constexpr (M_TILE == 64) return 2;
    else if constexpr (M_TILE == 96) return 3;
    else return 2; // M_TILE == 128
}

template <int M_TILE, int N_TILE>
__host__ __device__ constexpr int ds41_w1w3_p15l_n_warps() {
    if constexpr (M_TILE == 96 && N_TILE == 192) return 4; // 3x4 = 384T, N_SUB = 6
    else if constexpr (N_TILE == 192) return 6;            // 2x6 = 384T, N_SUB = 4
    else if constexpr (M_TILE == 128 && N_TILE == 96) return 6; // 2x6 = 384T, N_SUB = 2
    else return 3;                                         // 1x3 or 2x3, N_SUB = 4 (2-CTA/SM!)
}

template <int M_TILE, int N_TILE>
__host__ __device__ constexpr int ds41_w1w3_p15l_threads() {
    return ds41_w1w3_p15l_m_warps<M_TILE, N_TILE>() * ds41_w1w3_p15l_n_warps<M_TILE, N_TILE>() * 32;
}

template <int M_TILE, int N_TILE, bool USE_LDMAT>
__host__ __device__ constexpr int ds41_w1w3_p15l_smem_bytes() {
    // 2-stage smA: 2 * M_TILE * 128 B
    // smB1 + smB3:
    //   - !USE_LDMAT: 2 stages * 2 matrices * N_TILE * 64 B
    //   - USE_LDMAT && N_TILE == 96: 2 stages * 2 matrices * N_TILE * 128 B (overlapped 2-stage!)
    //   - USE_LDMAT && N_TILE == 192: 1 stage * 2 matrices * N_TILE * 128 B (reg-pipelined 1-stage!)
    constexpr int smA_b = 2 * M_TILE * 128;
    constexpr int smB_b = (!USE_LDMAT)
        ? (2 * 2 * N_TILE * 64)
        : ((N_TILE == 96) ? (2 * 2 * N_TILE * 128) : (1 * 2 * N_TILE * 128));
    constexpr int epi_b = M_TILE * N_TILE + M_TILE * 12 * 4;
    constexpr int raw = (smA_b + smB_b > epi_b) ? (smA_b + smB_b) : epi_b;
    return ((raw + 4095) / 4096) * 4096;
}

struct Ds41P15lW1W3Meta {
    const uint8_t* w1_e;
    const uint8_t* w3_e;
    uint64_t x_pol;
    uint64_t w_pol;
    int p0, m_off, m_valid, col_base, k_steps, a_lim;
};

template <int M_TILE, int N_TILE = 192, bool USE_LDMAT = false>
__global__ __maxnreg__(168) void rt_prefill_moe_w1w3_p15l_ldmat_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ tile_ei,
    const int32_t* __restrict__ tile_moff,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int K, int N
) {
    static_assert(M_TILE == 32 || M_TILE == 64 || M_TILE == 96 || M_TILE == 128);
    static_assert(N_TILE == 96 || N_TILE == 192);
    static_assert(!(USE_LDMAT && M_TILE == 96 && N_TILE == 192), "Use USE_LDMAT=false for M96xN192 zero-spill");

    constexpr int K_STEP  = 128;
    constexpr int M_WARPS = ds41_w1w3_p15l_m_warps<M_TILE, N_TILE>();
    constexpr int N_WARPS = ds41_w1w3_p15l_n_warps<M_TILE, N_TILE>();
    constexpr int THREADS = M_WARPS * N_WARPS * 32;
    constexpr int M_SUB   = M_TILE / (M_WARPS * 16);
    constexpr int N_SUB   = N_TILE / (N_WARPS * 8);
    static_assert(N_SUB == 2 || N_SUB == 4 || N_SUB == 6);

    constexpr bool LDMAT_ONE_STAGE_B = (USE_LDMAT && N_TILE == 192);
    constexpr int B_STAGE_U4 = USE_LDMAT ? (8 * N_TILE) : (4 * N_TILE);
    constexpr int B_STAGES   = LDMAT_ONE_STAGE_B ? 1 : 2;
    constexpr int B_TOT      = N_TILE * 4;
    constexpr int B_ITERS    = (B_TOT + THREADS - 1) / THREADS;

    if (static_cast<int>(blockIdx.y) >= *d_num_tiles) return;

    extern __shared__ uint8_t dyn_p15l_w1w3[];
    __shared__ Ds41P15lW1W3Meta meta;
    __shared__ __align__(16) uint32_t smSFA[2][M_TILE];
    __shared__ __align__(16) uint32_t smSFB1[2][N_TILE];
    __shared__ __align__(16) uint32_t smSFB3[2][N_TILE];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];
    __shared__ const uint8_t* sm_sp_row[2 * N_TILE];
    __shared__ uint8_t  sm_sc_mode[2 * N_TILE];
    __shared__ uint8_t  sm_sc_base[2 * N_TILE];
    __shared__ uint32_t sm_sc_bits[2 * N_TILE][5];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const int wt = static_cast<int>(blockIdx.y);
        const int nt = static_cast<int>(blockIdx.x);
        const int ei = tile_ei[wt];
        const int mo = tile_moff[wt];
        const int p0 = expert_offs[ei];
        const int mc = expert_offs[ei + 1] - p0;
        const int mv = (mo < mc) ? min(M_TILE, mc - mo) : 0;
        const int e  = active_exp[ei];
        const uint64_t ef = dev_evict_first_pol();
        const uint64_t el = dev_evict_last_pol();
        meta.w1_e     = w1_ptrs[e];
        meta.w3_e     = w3_ptrs[e];
        meta.x_pol    = (nt < (N / N_TILE) - 1) ? el : ef;
        meta.w_pol    = (mo + M_TILE < mc) ? el : ef;
        meta.p0       = p0;
        meta.m_off    = mo;
        meta.m_valid  = mv;
        meta.col_base = nt * N_TILE;
        meta.k_steps  = K / K_STEP;
        meta.a_lim    = mv * 8;
    }
    __syncthreads();
    if (meta.m_valid <= 0) return;

    const int k_blks = K >> 5;
    const bool preload_m1 = (K == 5120);
    {
        if (tid < M_TILE) {
            const bool v = (tid < meta.m_valid);
            sm_rids[tid] = v ? expert_rows[meta.p0 + meta.m_off + tid] : -1;
            sm_rw[tid]   = v ? __ldg(pair_rw + meta.p0 + meta.m_off + tid) : 0.0f;
        }
        const int r_end = min(M_TILE, (meta.m_valid + 15) & ~15);
        uint4* smA = reinterpret_cast<uint4*>(dyn_p15l_w1w3);
        for (int u = tid + meta.m_valid * 8; u < r_end * 8; u += THREADS) {
            const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
            smA[mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
            smA[M_TILE * 8 + mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        const int e = active_exp[tile_ei[blockIdx.y]];
        const uint8_t*  s1_e = s1_ptrs[e];
        const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
        const uint8_t*  s3_e = s3_ptrs[e];
        const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;
        for (int idx = tid; idx < 2 * N_TILE; idx += THREADS) {
            const bool is3 = (idx >= N_TILE);
            const int sc_row = meta.col_base + (is3 ? (idx - N_TILE) : idx);
            const uint8_t*  s_e = is3 ? s3_e : s1_e;
            const uint32_t* o_e = is3 ? o3_e : o1_e;
            if (o_e == nullptr) {
                sm_sp_row[idx]  = s_e + static_cast<size_t>(sc_row) * k_blks;
                sm_sc_mode[idx] = 255u;
                sm_sc_base[idx] = 127u;
            } else {
                const uint8_t* sp = s_e + __ldg(o_e + sc_row);
                const uint8_t mode = __ldg(sp);
                sm_sp_row[idx]  = sp;
                sm_sc_mode[idx] = mode;
                if (mode == 1u) {
                    sm_sc_base[idx] = __ldg(sp + 1);
                    if (preload_m1) {
                        #pragma unroll
                        for (int w = 0; w < 5; ++w) {
                            const uint8_t* p = sp + 2 + w * 4;
                            sm_sc_bits[idx][w] = static_cast<uint32_t>(__ldg(p + 0))
                                               | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                                               | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
                                               | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
                        }
                    }
                } else if (mode == 2u) {
                    sm_sc_base[idx] = __ldg(sp + 1);
                } else {
                    sm_sc_base[idx] = 127u;
                }
            }
        }
    }
    __syncthreads();

    auto read_4sc_fallback = [&](const uint8_t* sp, uint8_t mode, uint8_t base, int kb0) -> uint32_t {
        if (mode == 255u) {
            const uint8_t* p = sp + kb0;
            if (kb0 + 4 <= k_blks && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
                return __ldg(reinterpret_cast<const uint32_t*>(p));
            }
            uint32_t s0 = (kb0 + 0 < k_blks) ? __ldg(p + 0) : 127u;
            uint32_t s1 = (kb0 + 1 < k_blks) ? __ldg(p + 1) : 127u;
            uint32_t s2 = (kb0 + 2 < k_blks) ? __ldg(p + 2) : 127u;
            uint32_t s3 = (kb0 + 3 < k_blks) ? __ldg(p + 3) : 127u;
            return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        if (mode == 1u) {
            const uint32_t b = base;
            const uint32_t bits = (__ldg(sp + 2 + (kb0 >> 3)) >> (kb0 & 7)) & 0x0Fu;
            uint32_t s0 = (kb0 + 0 < k_blks) ? (b + ((bits >> 0) & 1u)) : 127u;
            uint32_t s1 = (kb0 + 1 < k_blks) ? (b + ((bits >> 1) & 1u)) : 127u;
            uint32_t s2 = (kb0 + 2 < k_blks) ? (b + ((bits >> 2) & 1u)) : 127u;
            uint32_t s3 = (kb0 + 3 < k_blks) ? (b + ((bits >> 3) & 1u)) : 127u;
            return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        if (mode == 2u) {
            const uint32_t b = base;
            const uint32_t byte = __ldg(sp + 2 + (kb0 >> 2));
            uint32_t s0 = (kb0 + 0 < k_blks) ? (b + ((byte >> 0) & 3u)) : 127u;
            uint32_t s1 = (kb0 + 1 < k_blks) ? (b + ((byte >> 2) & 3u)) : 127u;
            uint32_t s2 = (kb0 + 2 < k_blks) ? (b + ((byte >> 4) & 3u)) : 127u;
            uint32_t s3 = (kb0 + 3 < k_blks) ? (b + ((byte >> 6) & 3u)) : 127u;
            return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        const uint8_t* p = sp + 1 + kb0;
        uint32_t s0 = (kb0 + 0 < k_blks) ? __ldg(p + 0) : 127u;
        uint32_t s1 = (kb0 + 1 < k_blks) ? __ldg(p + 1) : 127u;
        uint32_t s2 = (kb0 + 2 < k_blks) ? __ldg(p + 2) : 127u;
        uint32_t s3 = (kb0 + 3 < k_blks) ? __ldg(p + 3) : 127u;
        return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    };

    uint4 rv1[USE_LDMAT ? B_ITERS : 1];
    uint4 rv3[USE_LDMAT ? B_ITERS : 1];

    auto issue_stage = [&](int stage, int ks_step) {
        const int kb0 = ks_step * 4;
        uint4* smA_st  = reinterpret_cast<uint4*>(dyn_p15l_w1w3) + stage * (M_TILE * 8);
        uint4* smB1_st = reinterpret_cast<uint4*>(dyn_p15l_w1w3) + 2 * M_TILE * 8 + (LDMAT_ONE_STAGE_B ? 0 : stage) * B_STAGE_U4;
        uint4* smB3_st = reinterpret_cast<uint4*>(dyn_p15l_w1w3) + 2 * M_TILE * 8 + B_STAGES * B_STAGE_U4 + (LDMAT_ONE_STAGE_B ? 0 : stage) * B_STAGE_U4;
        const uint64_t xp = meta.x_pol, wp = meta.w_pol;
        const int al = meta.a_lim, cb = meta.col_base;

        #pragma unroll 1
        for (int u = tid; u < al; u += THREADS) {
            const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
            const uint4* src = reinterpret_cast<const uint4*>(
                x_fp8 + static_cast<size_t>(sm_rids[mr]) * K + kb0 * 32);
            dev_cp_async_16b_pol(&smA_st[mr * 8 + sw], src + c16, xp);
        }

        const uint8_t* w1 = meta.w1_e;
        const uint8_t* w3 = meta.w3_e;
        if constexpr (!USE_LDMAT) {
            #pragma unroll 1
            for (int bi = 0; bi < B_ITERS; ++bi) {
                const int u = tid + bi * THREADS;
                if (u < B_TOT) {
                    const int ln = u >> 2, kb_l = u & 3, sw = kb_l ^ ((ln >> 1) & 3);
                    const size_t ro = static_cast<size_t>(cb + ln) * (K >> 1);
                    dev_cp_async_16b_pol(&smB1_st[ln * 4 + sw], reinterpret_cast<const uint4*>(w1 + ro) + kb0 + kb_l, wp);
                    dev_cp_async_16b_pol(&smB3_st[ln * 4 + sw], reinterpret_cast<const uint4*>(w3 + ro) + kb0 + kb_l, wp);
                }
            }
        } else {
            #pragma unroll
            for (int bi = 0; bi < B_ITERS; ++bi) {
                const int u = tid + bi * THREADS;
                if (u < B_TOT) {
                    const int ln = u >> 2, kb_l = u & 3;
                    const size_t ro = static_cast<size_t>(cb + ln) * (K >> 1);
                    rv1[bi] = dev_ld_u4_cg_pol(reinterpret_cast<const uint4*>(w1 + ro) + kb0 + kb_l, wp);
                    rv3[bi] = dev_ld_u4_cg_pol(reinterpret_cast<const uint4*>(w3 + ro) + kb0 + kb_l, wp);
                }
            }
        }
        dev_cp_async_commit();

        for (int idx = tid; idx < 2 * N_TILE; idx += THREADS) {
            uint32_t pk;
            const uint8_t mode = sm_sc_mode[idx];
            if (mode == 1u && preload_m1) {
                const uint32_t wi = static_cast<uint32_t>(ks_step) >> 3;
                const uint32_t sh = (static_cast<uint32_t>(ks_step) & 7u) * 4u;
                const uint32_t bits = (sm_sc_bits[idx][wi] >> sh) & 0x0Fu;
                const uint32_t b = sm_sc_base[idx];
                pk = (b + ((bits >> 0) & 1u))
                   | ((b + ((bits >> 1) & 1u)) << 8)
                   | ((b + ((bits >> 2) & 1u)) << 16)
                   | ((b + ((bits >> 3) & 1u)) << 24);
            } else {
                pk = read_4sc_fallback(sm_sp_row[idx], mode, sm_sc_base[idx], kb0);
            }
            if (idx < N_TILE) smSFB1[stage][idx] = pk;
            else              smSFB3[stage][idx - N_TILE] = pk;
        }
        for (int r = tid; r < M_TILE; r += THREADS) {
            const int rid = sm_rids[r];
            smSFA[stage][r] = (rid >= 0)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_scale + static_cast<size_t>(rid) * k_blks + kb0))
                : 0x7F7F7F7Fu;
        }
    };

    auto commit_b_sts = [&](int stage) {
        if constexpr (USE_LDMAT) {
            uint4* smB1_st = reinterpret_cast<uint4*>(dyn_p15l_w1w3) + 2 * M_TILE * 8 + (LDMAT_ONE_STAGE_B ? 0 : stage) * B_STAGE_U4;
            uint4* smB3_st = reinterpret_cast<uint4*>(dyn_p15l_w1w3) + 2 * M_TILE * 8 + B_STAGES * B_STAGE_U4 + (LDMAT_ONE_STAGE_B ? 0 : stage) * B_STAGE_U4;
            #pragma unroll
            for (int bi = 0; bi < B_ITERS; ++bi) {
                const int u = tid + bi * THREADS;
                if (u < B_TOT) {
                    const int ln = u >> 2, kb_l = u & 3;
                    *reinterpret_cast<uint2*>(&smB1_st[(kb_l * 2 + 0) * N_TILE + ln]) = make_uint2(rv1[bi].x, rv1[bi].y);
                    *reinterpret_cast<uint2*>(&smB1_st[(kb_l * 2 + 1) * N_TILE + ln]) = make_uint2(rv1[bi].z, rv1[bi].w);
                    *reinterpret_cast<uint2*>(&smB3_st[(kb_l * 2 + 0) * N_TILE + ln]) = make_uint2(rv3[bi].x, rv3[bi].y);
                    *reinterpret_cast<uint2*>(&smB3_st[(kb_l * 2 + 1) * N_TILE + ln]) = make_uint2(rv3[bi].z, rv3[bi].w);
                }
            }
        }
    };

    float g0[M_SUB][N_SUB], g1[M_SUB][N_SUB], g2[M_SUB][N_SUB], g3[M_SUB][N_SUB];
    float u0[M_SUB][N_SUB], u1[M_SUB][N_SUB], u2[M_SUB][N_SUB], u3[M_SUB][N_SUB];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni) {
            g0[mi][ni] = g1[mi][ni] = g2[mi][ni] = g3[mi][ni] = 0.0f;
            u0[mi][ni] = u1[mi][ni] = u2[mi][ni] = u3[mi][ni] = 0.0f;
        }

    issue_stage(0, 0);
    commit_b_sts(0);
    dev_cp_async_wait0();
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int mw      = warp_id / N_WARPS;
    const int nw      = warp_id - mw * N_WARPS;
    const int wm      = mw * (M_SUB * 16);
    const int wn      = nw * (N_SUB * 8);
    const int m_sub_act = min(M_SUB, max(0, (meta.m_valid - wm + 15) >> 4));
    const int b_ldm_kh   = (lane >> 3) & 1;
    const int b_ldm_col0 = wn + ((lane >> 4) << 3) + (lane & 7);

    auto compute_kb = [&](auto kb_tag, int cur_st) {
        if (m_sub_act <= 0) return;
        constexpr int kb_in = decltype(kb_tag)::value;
        const uint4* smA_c  = reinterpret_cast<const uint4*>(dyn_p15l_w1w3) + cur_st * (M_TILE * 8);
        const uint4* smB1_c = reinterpret_cast<const uint4*>(dyn_p15l_w1w3) + 2 * M_TILE * 8 + (LDMAT_ONE_STAGE_B ? 0 : cur_st) * B_STAGE_U4;
        const uint4* smB3_c = reinterpret_cast<const uint4*>(dyn_p15l_w1w3) + 2 * M_TILE * 8 + B_STAGES * B_STAGE_U4 + (LDMAT_ONE_STAGE_B ? 0 : cur_st) * B_STAGE_U4;

        if constexpr (M_SUB == 2 && N_SUB == 6) {
            // Zero-spill schedule for M96xN192 (384T, 96 acc regs): load A[0..1] ONCE, stream B1 then B3!
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
            uint32_t sfa0 = 0x7F7F7F7Fu, sfa1 = 0x7F7F7F7Fu;
            {
                const int ar = wm + (lane & 15), ac = kb_in * 2 + (lane >> 4);
                dev_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                sfa0 = smSFA[cur_st][(t & 1) ? (wm + g + 8) : (wm + g)];
            }
            if (m_sub_act > 1) {
                const int ar = wm + 16 + (lane & 15), ac = kb_in * 2 + (lane >> 4);
                dev_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                sfa1 = smSFA[cur_st][(t & 1) ? (wm + 16 + g + 8) : (wm + 16 + g)];
            }
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                const int col = wn + ni * 8 + g, swb = kb_in ^ ((col >> 1) & 3);
                const uint8_t* p1 = reinterpret_cast<const uint8_t*>(&smB1_c[col * 4 + swb]);
                uint32_t b0, b1;
                dev_expand_8fp4_to_mxf8f6f4_b(
                    __byte_perm(static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p1 + t * 2)),
                                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p1 + 8 + t * 2)), 0x5410u),
                    b0, b1);
                const uint32_t sfb = smSFB1[cur_st][col];
                dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(g0[0][ni], g1[0][ni], g2[0][ni], g3[0][ni], a0_0, a1_0, a2_0, a3_0, b0, b1, sfa0, sfb);
                if (m_sub_act > 1)
                    dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(g0[1][ni], g1[1][ni], g2[1][ni], g3[1][ni], a0_1, a1_1, a2_1, a3_1, b0, b1, sfa1, sfb);
            }
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                const int col = wn + ni * 8 + g, swb = kb_in ^ ((col >> 1) & 3);
                const uint8_t* p3 = reinterpret_cast<const uint8_t*>(&smB3_c[col * 4 + swb]);
                uint32_t b0, b1;
                dev_expand_8fp4_to_mxf8f6f4_b(
                    __byte_perm(static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p3 + t * 2)),
                                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p3 + 8 + t * 2)), 0x5410u),
                    b0, b1);
                const uint32_t sfb = smSFB3[cur_st][col];
                dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(u0[0][ni], u1[0][ni], u2[0][ni], u3[0][ni], a0_0, a1_0, a2_0, a3_0, b0, b1, sfa0, sfb);
                if (m_sub_act > 1)
                    dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(u0[1][ni], u1[1][ni], u2[1][ni], u3[1][ni], a0_1, a1_1, a2_1, a3_1, b0, b1, sfa1, sfb);
            }
        } else if constexpr (USE_LDMAT) {
            uint32_t a0[M_SUB], a1[M_SUB], a2[M_SUB], a3[M_SUB];
            uint32_t sfa_pk[M_SUB];
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) if (mi < m_sub_act) {
                const int ar = wm + mi * 16 + (lane & 15), ac = kb_in * 2 + (lane >> 4);
                dev_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                const int r0 = wm + mi * 16 + g;
                sfa_pk[mi] = smSFA[cur_st][(t & 1) ? (r0 + 8) : r0];
            }
            const int b_row_off = (kb_in * 2 + b_ldm_kh) * N_TILE + b_ldm_col0;
            #pragma unroll
            for (int pair = 0; pair < N_SUB / 2; ++pair) {
                uint32_t b0, b1, b2, b3;
                dev_ldmatrix_b4x16_x4_mxfp4(b0, b1, b2, b3, &smB1_c[b_row_off + pair * 16]);
                const uint32_t sf0 = smSFB1[cur_st][wn + (pair * 2 + 0) * 8 + g];
                const uint32_t sf1 = smSFB1[cur_st][wn + (pair * 2 + 1) * 8 + g];
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) if (mi < m_sub_act) {
                    dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(g0[mi][pair*2+0], g1[mi][pair*2+0], g2[mi][pair*2+0], g3[mi][pair*2+0], a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sfa_pk[mi], sf0);
                    dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(g0[mi][pair*2+1], g1[mi][pair*2+1], g2[mi][pair*2+1], g3[mi][pair*2+1], a0[mi], a1[mi], a2[mi], a3[mi], b2, b3, sfa_pk[mi], sf1);
                }
                dev_ldmatrix_b4x16_x4_mxfp4(b0, b1, b2, b3, &smB3_c[b_row_off + pair * 16]);
                const uint32_t sf3_0 = smSFB3[cur_st][wn + (pair * 2 + 0) * 8 + g];
                const uint32_t sf3_1 = smSFB3[cur_st][wn + (pair * 2 + 1) * 8 + g];
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) if (mi < m_sub_act) {
                    dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(u0[mi][pair*2+0], u1[mi][pair*2+0], u2[mi][pair*2+0], u3[mi][pair*2+0], a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sfa_pk[mi], sf3_0);
                    dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(u0[mi][pair*2+1], u1[mi][pair*2+1], u2[mi][pair*2+1], u3[mi][pair*2+1], a0[mi], a1[mi], a2[mi], a3[mi], b2, b3, sfa_pk[mi], sf3_1);
                }
            }
        } else {
            uint32_t b1_0[N_SUB], b1_1[N_SUB], b3_0[N_SUB], b3_1[N_SUB];
            uint32_t sfb1[N_SUB], sfb3[N_SUB];
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                const int col = wn + ni * 8 + g, swb = kb_in ^ ((col >> 1) & 3);
                const uint8_t* p1 = reinterpret_cast<const uint8_t*>(&smB1_c[col * 4 + swb]);
                const uint8_t* p3 = reinterpret_cast<const uint8_t*>(&smB3_c[col * 4 + swb]);
                dev_expand_8fp4_to_mxf8f6f4_b(
                    __byte_perm(static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p1 + t * 2)),
                                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p1 + 8 + t * 2)), 0x5410u),
                    b1_0[ni], b1_1[ni]);
                dev_expand_8fp4_to_mxf8f6f4_b(
                    __byte_perm(static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p3 + t * 2)),
                                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p3 + 8 + t * 2)), 0x5410u),
                    b3_0[ni], b3_1[ni]);
                sfb1[ni] = smSFB1[cur_st][col];
                sfb3[ni] = smSFB3[cur_st][col];
            }
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) if (mi < m_sub_act) {
                uint32_t a0, a1, a2, a3;
                const int ar = wm + mi * 16 + (lane & 15), ac = kb_in * 2 + (lane >> 4);
                dev_ldmatrix_x4(a0, a1, a2, a3, &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                const int r0 = wm + mi * 16 + g;
                const uint32_t sfa = smSFA[cur_st][(t & 1) ? (r0 + 8) : r0];
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(g0[mi][ni], g1[mi][ni], g2[mi][ni], g3[mi][ni], a0, a1, a2, a3, b1_0[ni], b1_1[ni], sfa, sfb1[ni]);
                    dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(u0[mi][ni], u1[mi][ni], u2[mi][ni], u3[mi][ni], a0, a1, a2, a3, b3_0[ni], b3_1[ni], sfa, sfb3[ni]);
                }
            }
        }
    };

    int cur = 0;
    #pragma unroll 1
    for (int ks = 0; ks < meta.k_steps; ++ks) {
        const int nxt = cur ^ 1;
        if (ks + 1 < meta.k_steps) issue_stage(nxt, ks + 1);
        if (m_sub_act > 0) {
            compute_kb(std::integral_constant<int, 0>{}, cur);
            compute_kb(std::integral_constant<int, 1>{}, cur);
            compute_kb(std::integral_constant<int, 2>{}, cur);
            compute_kb(std::integral_constant<int, 3>{}, cur);
        }
        if (ks + 1 < meta.k_steps) {
            if constexpr (LDMAT_ONE_STAGE_B) __syncthreads();
            commit_b_sts(nxt);
            dev_cp_async_wait0();
            __syncthreads();
        }
        cur = nxt;
    }
    __syncthreads();

    auto exact1214_swiglu_rw = [](float ga, float ua, float rw) -> float {
        float g_bf = __bfloat162float(__float2bfloat16(ga));
        float u_bf = __bfloat162float(__float2bfloat16(ua));
        g_bf = fminf(g_bf, kSwiGluLimit);
        u_bf = fmaxf(-kSwiGluLimit, fminf(u_bf, kSwiGluLimit));
        float a = __fmul_rn(g_bf / (1.0f + expf(-g_bf)), u_bf);
        return __bfloat162float(__float2bfloat16(__fmul_rn(rw, a)));
    };

    const uint64_t ef = dev_evict_first_pol();
    uint8_t* smOut = dyn_p15l_w1w3;
    const int mv       = meta.m_valid;
    const int p0       = meta.p0;
    const int m_off    = meta.m_off;
    const int col_base = meta.col_base;
    const int n_blks   = N >> 5;
    const int n_blk_cta = col_base >> 5;

    if constexpr (N_SUB == 4) {
        // ZERO-SYNC IN-WARP EPILOGUE: each warp owns an exact 32-col MXFP8 block!
        if (m_sub_act > 0) {
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) if (mi < m_sub_act) {
                const int r0 = wm + mi * 16 + g, r1 = r0 + 8;
                const float rw0 = (r0 < mv) ? sm_rw[r0] : 0.0f;
                const float rw1 = (r1 < mv) ? sm_rw[r1] : 0.0f;
                float a0 = 0.0f, a1 = 0.0f;
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    g0[mi][ni] = exact1214_swiglu_rw(g0[mi][ni], u0[mi][ni], rw0);
                    g1[mi][ni] = exact1214_swiglu_rw(g1[mi][ni], u1[mi][ni], rw0);
                    a0 = fmaxf(a0, fmaxf(fabsf(g0[mi][ni]), fabsf(g1[mi][ni])));
                    g2[mi][ni] = exact1214_swiglu_rw(g2[mi][ni], u2[mi][ni], rw1);
                    g3[mi][ni] = exact1214_swiglu_rw(g3[mi][ni], u3[mi][ni], rw1);
                    a1 = fmaxf(a1, fmaxf(fabsf(g2[mi][ni]), fabsf(g3[mi][ni])));
                }
                a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, 1));
                a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, 2));
                a1 = fmaxf(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, 1));
                a1 = fmaxf(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, 2));
                if (r0 < mv) {
                    const uint8_t s = dev_ue8m0_from_amax_fp8(a0);
                    const float inv = dev_ue8m0_to_inv_float(s);
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
#if DS41_HAS_PTX92_DEQUANT
                        const uint16_t pk = ds41::prim::float2_to_fp8_e4m3x2_clamped(
                            __fmul_rn(g0[mi][ni], inv), __fmul_rn(g1[mi][ni], inv));
#else
                        const uint16_t pk = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g0[mi][ni], inv)))))
                                          | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g1[mi][ni], inv))))) << 8);
#endif
                        std::memcpy(&smOut[r0 * N_TILE + wn + ni * 8 + t * 2], &pk, sizeof(pk));
                    }
                    if (t == 0) dev_st_u8_pol(act_sc_out + static_cast<size_t>(p0 + m_off + r0) * n_blks + n_blk_cta + nw, s, ef);
                }
                if (r1 < mv) {
                    const uint8_t s = dev_ue8m0_from_amax_fp8(a1);
                    const float inv = dev_ue8m0_to_inv_float(s);
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
#if DS41_HAS_PTX92_DEQUANT
                        const uint16_t pk = ds41::prim::float2_to_fp8_e4m3x2_clamped(
                            __fmul_rn(g2[mi][ni], inv), __fmul_rn(g3[mi][ni], inv));
#else
                        const uint16_t pk = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g2[mi][ni], inv)))))
                                          | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g3[mi][ni], inv))))) << 8);
#endif
                        std::memcpy(&smOut[r1 * N_TILE + wn + ni * 8 + t * 2], &pk, sizeof(pk));
                    }
                    if (t == 0) dev_st_u8_pol(act_sc_out + static_cast<size_t>(p0 + m_off + r1) * n_blks + n_blk_cta + nw, s, ef);
                }
            }
        }
    } else if constexpr (N_SUB == 2) {
        float* smAmax = reinterpret_cast<float*>(dyn_p15l_w1w3 + M_TILE * N_TILE);
        if (m_sub_act > 0) {
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) if (mi < m_sub_act) {
                const int r0 = wm + mi * 16 + g, r1 = r0 + 8;
                const float rw0 = (r0 < mv) ? sm_rw[r0] : 0.0f;
                const float rw1 = (r1 < mv) ? sm_rw[r1] : 0.0f;
                float a0 = 0.0f, a1 = 0.0f;
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    g0[mi][ni] = exact1214_swiglu_rw(g0[mi][ni], u0[mi][ni], rw0);
                    g1[mi][ni] = exact1214_swiglu_rw(g1[mi][ni], u1[mi][ni], rw0);
                    a0 = fmaxf(a0, fmaxf(fabsf(g0[mi][ni]), fabsf(g1[mi][ni])));
                    g2[mi][ni] = exact1214_swiglu_rw(g2[mi][ni], u2[mi][ni], rw1);
                    g3[mi][ni] = exact1214_swiglu_rw(g3[mi][ni], u3[mi][ni], rw1);
                    a1 = fmaxf(a1, fmaxf(fabsf(g2[mi][ni]), fabsf(g3[mi][ni])));
                }
                a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, 1));
                a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, 2));
                a1 = fmaxf(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, 1));
                a1 = fmaxf(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, 2));
                if (t == 0) {
                    if (r0 < mv) smAmax[r0 * N_WARPS + nw] = a0;
                    if (r1 < mv) smAmax[r1 * N_WARPS + nw] = a1;
                }
            }
        }
        __syncthreads();
        const int nw_pair = nw >> 1, nw_lo = nw & ~1, nw_hi = nw | 1;
        if (m_sub_act > 0) {
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) if (mi < m_sub_act) {
                const int r0 = wm + mi * 16 + g, r1 = r0 + 8;
                if (r0 < mv) {
                    const uint8_t s = dev_ue8m0_from_amax_fp8(fmaxf(smAmax[r0 * N_WARPS + nw_lo], smAmax[r0 * N_WARPS + nw_hi]));
                    const float inv = dev_ue8m0_to_inv_float(s);
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
#if DS41_HAS_PTX92_DEQUANT
                        const uint16_t pk = ds41::prim::float2_to_fp8_e4m3x2_clamped(
                            __fmul_rn(g0[mi][ni], inv), __fmul_rn(g1[mi][ni], inv));
#else
                        const uint16_t pk = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g0[mi][ni], inv)))))
                                          | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g1[mi][ni], inv))))) << 8);
#endif
                        std::memcpy(&smOut[r0 * N_TILE + wn + ni * 8 + t * 2], &pk, sizeof(pk));
                    }
                    if ((nw & 1) == 0 && t == 0) dev_st_u8_pol(act_sc_out + static_cast<size_t>(p0 + m_off + r0) * n_blks + n_blk_cta + nw_pair, s, ef);
                }
                if (r1 < mv) {
                    const uint8_t s = dev_ue8m0_from_amax_fp8(fmaxf(smAmax[r1 * N_WARPS + nw_lo], smAmax[r1 * N_WARPS + nw_hi]));
                    const float inv = dev_ue8m0_to_inv_float(s);
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
#if DS41_HAS_PTX92_DEQUANT
                        const uint16_t pk = ds41::prim::float2_to_fp8_e4m3x2_clamped(
                            __fmul_rn(g2[mi][ni], inv), __fmul_rn(g3[mi][ni], inv));
#else
                        const uint16_t pk = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g2[mi][ni], inv)))))
                                          | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g3[mi][ni], inv))))) << 8);
#endif
                        std::memcpy(&smOut[r1 * N_TILE + wn + ni * 8 + t * 2], &pk, sizeof(pk));
                    }
                    if ((nw & 1) == 0 && t == 0) dev_st_u8_pol(act_sc_out + static_cast<size_t>(p0 + m_off + r1) * n_blks + n_blk_cta + nw_pair, s, ef);
                }
            }
        }
    } else {
        // N_SUB == 6 (48 cols/warp = 3 x 16-col groups -> 12 groups across 4 N-warps = 6 x 32-col MXFP8 blocks)
        float* smAmax = reinterpret_cast<float*>(dyn_p15l_w1w3 + M_TILE * N_TILE);
        if (m_sub_act > 0) {
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) if (mi < m_sub_act) {
                const int r0 = wm + mi * 16 + g, r1 = r0 + 8;
                const float rw0 = (r0 < mv) ? sm_rw[r0] : 0.0f;
                const float rw1 = (r1 < mv) ? sm_rw[r1] : 0.0f;
                #pragma unroll
                for (int pair = 0; pair < 3; ++pair) {
                    float a0 = 0.0f, a1 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int ni = pair * 2 + k;
                        g0[mi][ni] = exact1214_swiglu_rw(g0[mi][ni], u0[mi][ni], rw0);
                        g1[mi][ni] = exact1214_swiglu_rw(g1[mi][ni], u1[mi][ni], rw0);
                        a0 = fmaxf(a0, fmaxf(fabsf(g0[mi][ni]), fabsf(g1[mi][ni])));
                        g2[mi][ni] = exact1214_swiglu_rw(g2[mi][ni], u2[mi][ni], rw1);
                        g3[mi][ni] = exact1214_swiglu_rw(g3[mi][ni], u3[mi][ni], rw1);
                        a1 = fmaxf(a1, fmaxf(fabsf(g2[mi][ni]), fabsf(g3[mi][ni])));
                    }
                    a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, 1));
                    a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, 2));
                    a1 = fmaxf(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, 1));
                    a1 = fmaxf(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, 2));
                    if (t == 0) {
                        if (r0 < mv) smAmax[r0 * 12 + nw * 3 + pair] = a0;
                        if (r1 < mv) smAmax[r1 * 12 + nw * 3 + pair] = a1;
                    }
                }
            }
        }
        __syncthreads();
        if (m_sub_act > 0) {
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) if (mi < m_sub_act) {
                const int r0 = wm + mi * 16 + g, r1 = r0 + 8;
                #pragma unroll
                for (int pair = 0; pair < 3; ++pair) {
                    const int s16 = nw * 3 + pair, b32 = s16 >> 1, slo = s16 & ~1, shi = s16 | 1;
                    if (r0 < mv) {
                        const uint8_t s = dev_ue8m0_from_amax_fp8(fmaxf(smAmax[r0 * 12 + slo], smAmax[r0 * 12 + shi]));
                        const float inv = dev_ue8m0_to_inv_float(s);
                        #pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int ni = pair * 2 + k;
#if DS41_HAS_PTX92_DEQUANT
                            const uint16_t pk = ds41::prim::float2_to_fp8_e4m3x2_clamped(
                                __fmul_rn(g0[mi][ni], inv), __fmul_rn(g1[mi][ni], inv));
#else
                            const uint16_t pk = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g0[mi][ni], inv)))))
                                              | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g1[mi][ni], inv))))) << 8);
#endif
                            std::memcpy(&smOut[r0 * N_TILE + wn + ni * 8 + t * 2], &pk, sizeof(pk));
                        }
                        if ((s16 & 1) == 0 && t == 0) dev_st_u8_pol(act_sc_out + static_cast<size_t>(p0 + m_off + r0) * n_blks + n_blk_cta + b32, s, ef);
                    }
                    if (r1 < mv) {
                        const uint8_t s = dev_ue8m0_from_amax_fp8(fmaxf(smAmax[r1 * 12 + slo], smAmax[r1 * 12 + shi]));
                        const float inv = dev_ue8m0_to_inv_float(s);
                        #pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int ni = pair * 2 + k;
#if DS41_HAS_PTX92_DEQUANT
                            const uint16_t pk = ds41::prim::float2_to_fp8_e4m3x2_clamped(
                                __fmul_rn(g2[mi][ni], inv), __fmul_rn(g3[mi][ni], inv));
#else
                            const uint16_t pk = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g2[mi][ni], inv)))))
                                              | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g3[mi][ni], inv))))) << 8);
#endif
                            std::memcpy(&smOut[r1 * N_TILE + wn + ni * 8 + t * 2], &pk, sizeof(pk));
                        }
                        if ((s16 & 1) == 0 && t == 0) dev_st_u8_pol(act_sc_out + static_cast<size_t>(p0 + m_off + r1) * n_blks + n_blk_cta + b32, s, ef);
                    }
                }
            }
        }
    }
    __syncthreads();

    constexpr int OUT_U4 = N_TILE / 16;
    const int total_out_u4 = mv * OUT_U4;
    for (int u = tid; u < total_out_u4; u += THREADS) {
        const int mr = u / OUT_U4;
        const int c16 = u - mr * OUT_U4;
        const uint4 v = reinterpret_cast<const uint4*>(smOut + mr * N_TILE)[c16];
        dev_st_u4_pol(reinterpret_cast<uint4*>(act_fp8_out + static_cast<size_t>(p0 + m_off + mr) * N + col_base) + c16, v, ef);
    }
}

// ============================================================================
// 4. Pass 15L L2-Locked Prefill MoE W2 Kernel
//    (`rt_prefill_moe_w2_p15l_ldmat_kernel`)
//
//    Key upgrades over `rt_prefill_moe_w2_p13e_kernel`:
//      - Batched `fence.acq_rel.gpu` (replacing heavyweight `__threadfence()`)
//      - `L2::evict_last` reuse of `act_fp8` across `nt_group` col-tiles
//      - Hardware `ldmatrix.b4x16_p64` path (`USE_LDMAT = true`) + direct
//        `cp.async.cg 16B` packed path (`USE_LDMAT = false`)
//      - Supports `N_TILE ∈ {128, 160, 256}` & `M_TILE ∈ {32, 64, 128}`
//        (including TRUE 2-CTA/SM `M64xN160` & `M64xN128` and 18 MiB L2-pinned
//        cyclic `M128xN256`!)
//      - Optional fused `shared_out` on slot 0 (`shared_in_band` or separate)
//      - Works on arbitrary SM counts (`48` SMs & `40` SMs for comm overlap)
//      - Strictly 100% 0-ULP bit-exact to `rt_prefill_moe_w2_p13e_kernel`!
// ============================================================================
__host__ __device__ inline int ds41_w2_p15l_nt_group(int M, int nt_per_band, int n_tile = 256, int forced_nt_group = 0) {
    if (forced_nt_group > 0) return (forced_nt_group < nt_per_band) ? forced_nt_group : nt_per_band;
    // Target <= 12 MiB active FP32 band footprint (or 16 MiB at M=16384 with N_TILE=256 + L2Pin!)
    const int target_bytes = (M <= 4096) ? (12 * 1024 * 1024) : (16 * 1024 * 1024);
    const int per_nt = (M > 0 ? M : 1) * n_tile * 4;
    int g = target_bytes / (per_nt > 0 ? per_nt : 1);
    if (g < 1) g = 1;
    return (g < nt_per_band) ? g : nt_per_band;
}

template <int M_TILE, int N_TILE>
__host__ __device__ constexpr int ds41_w2_p15l_m_warps() {
    return (M_TILE == 32) ? 1 : 2;
}

template <int M_TILE, int N_TILE>
__host__ __device__ constexpr int ds41_w2_p15l_n_warps() {
    return N_TILE / 32; // 4 for N=128, 5 for N=160, 8 for N=256 (always N_SUB = 4!)
}

template <int M_TILE, int N_TILE>
__host__ __device__ constexpr int ds41_w2_p15l_threads() {
    return ds41_w2_p15l_m_warps<M_TILE, N_TILE>() * ds41_w2_p15l_n_warps<M_TILE, N_TILE>() * 32;
}

template <int M_TILE, int N_TILE, bool USE_LDMAT>
__host__ __device__ constexpr int ds41_w2_p15l_smem_bytes() {
    constexpr int smA_b = 2 * M_TILE * 128;
    constexpr int smB_b = USE_LDMAT ? (2 * N_TILE * 128) : (2 * N_TILE * 64);
    constexpr int chunk_rows = (M_TILE / ds41_w2_p15l_m_warps<M_TILE, N_TILE>());
    constexpr int smOut_b = chunk_rows * N_TILE * 4;
    constexpr int raw = (smA_b + smB_b > smOut_b) ? (smA_b + smB_b) : smOut_b;
    return ((raw + 4095) / 4096) * 4096;
}

template <int M_TILE, int N_TILE = 256, bool INPLACE_DST = true, bool USE_LDMAT = false>
__global__ __maxnreg__(128) void rt_prefill_moe_w2_p15l_ldmat_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ tile_ei,
    const int32_t* __restrict__ tile_moff,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    const float* __restrict__ shared_out,
    float* __restrict__ out_fp32_band,
    uint32_t* __restrict__ ticket_band,
    float* __restrict__ moe_out_f32,
    uint32_t* __restrict__ work_ctr,
    int N, int nt_start, int nt_per_band,
    int out_row_stride = 0, int out_col_base = 0,
    bool shared_in_band = false,
    int forced_nt_group = 0,
    const int32_t* __restrict__ expert_ends = nullptr,
    int tok_sub_offset = 0,
    int m_est_override = 0
) {
    static_assert(M_TILE == 32 || M_TILE == 64 || M_TILE == 128);
    static_assert(N_TILE == 128 || N_TILE == 160 || N_TILE == 256);
    static_assert(!(USE_LDMAT && N_TILE == 256 && M_TILE == 128), "M128xN256 with 2-stage b4x16_p64 exceeds 96KB SMEM; use M64 or N128/N160");

    constexpr int K       = 576;
    constexpr int K_BLKS  = 18;
    constexpr int M_WARPS = ds41_w2_p15l_m_warps<M_TILE, N_TILE>();
    constexpr int N_WARPS = ds41_w2_p15l_n_warps<M_TILE, N_TILE>();
    constexpr int WARPS   = M_WARPS * N_WARPS;
    constexpr int THREADS = WARPS * 32;
    constexpr int M_SUB   = M_TILE / (M_WARPS * 16);
    constexpr int N_SUB   = 4;
    constexpr int B_STAGE_U4 = USE_LDMAT ? (8 * N_TILE) : (4 * N_TILE);
    constexpr int B_LD_ITERS = (N_TILE * 4 + THREADS - 1) / THREADS;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int mw      = warp_id / N_WARPS;
    const int nw      = warp_id - mw * N_WARPS;
    const int wm      = mw * (M_SUB * 16);
    const int wn      = nw * 32;

    const int n_tiles     = *d_num_tiles;
    const int total_tiles = n_tiles * nt_per_band;
    const int m_est       = (m_est_override > 0) ? m_est_override : max(1, __ldg(expert_offs + kNumRoutedExperts) / kTopK);
    const int target_b    = (m_est <= 4096) ? (12 * 1024 * 1024) : (16 * 1024 * 1024);
    const int auto_grp    = max(1, target_b / max(1, m_est * N_TILE * 4));
    const int nt_group    = (forced_nt_group > 0) ? min(nt_per_band, forced_nt_group) : min(nt_per_band, auto_grp);
    const int grp_tiles   = n_tiles * nt_group;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    extern __shared__ uint8_t dyn_p15l_w2[];
    uint4* smA_base = reinterpret_cast<uint4*>(dyn_p15l_w2);
    uint4* smB_base = smA_base + 2 * M_TILE * 8;
    float* smOut    = reinterpret_cast<float*>(dyn_p15l_w2);
    __shared__ __align__(16) uint32_t smSFA[5][M_TILE];
    __shared__ __align__(16) uint32_t smSFB[5][N_TILE];
    __shared__ int32_t sm_tok[M_TILE];
    __shared__ uint8_t sm_slot[M_TILE];
    __shared__ int sm_tile_id;

    const int a_lane_r   = lane & 15;
    const int a_lane_c   = lane >> 4;
    const int b_ldm_kh   = (lane >> 3) & 1;
    const int b_ldm_col0 = wn + ((lane >> 4) << 3) + (lane & 7);

    while (true) {
        if (tid == 0) sm_tile_id = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int tile_id = sm_tile_id;
        if (tile_id >= total_tiles) break;

        const int g_idx      = tile_id / grp_tiles;
        const int rem        = tile_id - g_idx * grp_tiles;
        const int nt_base    = g_idx * nt_group;
        const int cur_grp    = min(nt_group, nt_per_band - nt_base);
        const int wt         = rem / cur_grp;
        const int loc_in_grp = rem - wt * cur_grp;
        const int nt_loc     = nt_base + loc_in_grp;
        const int col_global = (nt_start + nt_loc) * N_TILE;

        const int ei      = tile_ei[wt];
        const int m_off   = tile_moff[wt];
        const int e       = active_exp[ei];
        const int p0      = expert_offs[ei];
        const int m_cnt   = (expert_ends ? expert_ends[ei] : expert_offs[ei + 1]) - p0;
        const int m_valid = min(M_TILE, m_cnt - m_off);

        const uint8_t* w2_e = w2_ptrs[e];
        const int base_row  = p0 + m_off;
        const uint64_t a_pol = (cur_grp > 1 && loc_in_grp < cur_grp - 1) ? el : ef;

        uint4 rb[USE_LDMAT ? B_LD_ITERS : 1];

        auto issue_cp = [&](int stage, int ks_step) {
            const int kb0 = ks_step * 4;
            const bool is_full = (ks_step < 4);
            uint4* smA_st = smA_base + stage * (M_TILE * 8);
            uint4* smB_st = smB_base + stage * B_STAGE_U4;

            const int a_tot = is_full ? (m_valid * 8) : (m_valid * 4);
            #pragma unroll 1
            for (int u = tid; u < a_tot; u += THREADS) {
                const int mr  = is_full ? (u >> 3) : (u >> 2);
                const int c16 = is_full ? (u & 7)  : (u & 3);
                const int sw  = c16 ^ (mr & 7);
                const uint4* src = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(base_row + mr) * K + kb0 * 32);
                dev_cp_async_16b_pol(&smA_st[mr * 8 + sw], src + c16, a_pol);
            }
            const int b_tot = is_full ? (N_TILE * 4) : (N_TILE * 2);
            if constexpr (!USE_LDMAT) {
                #pragma unroll 1
                for (int u = tid; u < b_tot; u += THREADS) {
                    const int ln  = is_full ? (u >> 2) : (u >> 1);
                    const int c16 = is_full ? (u & 3)  : (u & 1);
                    const int sw  = c16 ^ ((ln >> 1) & 3);
                    const uint4* src = reinterpret_cast<const uint4*>(
                        w2_e + static_cast<size_t>(col_global + ln) * (K >> 1)) + kb0 + c16;
                    dev_cp_async_16b_pol(&smB_st[ln * 4 + sw], src, ef);
                }
            } else {
                #pragma unroll
                for (int bi = 0; bi < B_LD_ITERS; ++bi) {
                    const int u = tid + bi * THREADS;
                    if (u < b_tot) {
                        const int ln  = is_full ? (u >> 2) : (u >> 1);
                        const int c16 = is_full ? (u & 3)  : (u & 1);
                        const uint4* src = reinterpret_cast<const uint4*>(
                            w2_e + static_cast<size_t>(col_global + ln) * (K >> 1)) + kb0 + c16;
                        rb[bi] = dev_ld_u4_cg_pol(src, ef);
                    }
                }
            }
            dev_cp_async_commit();
        };

        auto commit_b_sts = [&](int stage, int ks_step) {
            if constexpr (USE_LDMAT) {
                const bool is_full = (ks_step < 4);
                const int b_tot = is_full ? (N_TILE * 4) : (N_TILE * 2);
                uint4* smB_st = smB_base + stage * B_STAGE_U4;
                #pragma unroll
                for (int bi = 0; bi < B_LD_ITERS; ++bi) {
                    const int u = tid + bi * THREADS;
                    if (u < b_tot) {
                        const int ln  = is_full ? (u >> 2) : (u >> 1);
                        const int c16 = is_full ? (u & 3)  : (u & 1);
                        *reinterpret_cast<uint2*>(&smB_st[(c16 * 2 + 0) * N_TILE + ln]) = make_uint2(rb[bi].x, rb[bi].y);
                        *reinterpret_cast<uint2*>(&smB_st[(c16 * 2 + 1) * N_TILE + ln]) = make_uint2(rb[bi].z, rb[bi].w);
                    }
                }
            }
        };

        const int r_end = min(M_TILE, (m_valid + 15) & ~15);
        for (int u = tid + m_valid * 8; u < r_end * 8; u += THREADS) {
            const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
            smA_base[mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
            smA_base[M_TILE * 8 + mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        issue_cp(0, 0);

        if (tid < m_valid) {
            sm_tok[tid]  = __ldg(expert_rows + base_row + tid) - tok_sub_offset;
            sm_slot[tid] = __ldg(pair_slot + base_row + tid);
        }
        for (int c = tid; c < N_TILE; c += THREADS) {
            const uint8_t*  s2_e = s2_ptrs[e];
            const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;
            const int sc_col = col_global + c;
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
                    smSFB[ks][c] = (b + ((bits >> 0) & 1u))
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
                    smSFB[ks][c] = (b + ((bv >> 0) & 3u))
                                 | ((b + ((bv >> 2) & 3u)) << 8)
                                 | (((ks < 4) ? (b + ((bv >> 4) & 3u)) : 127u) << 16)
                                 | (((ks < 4) ? (b + ((bv >> 6) & 3u)) : 127u) << 24);
                }
            } else {
                const uint8_t* p0_s = (mode2_row == 255u) ? sp2_row : (sp2_row + 1);
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint8_t* p = p0_s + ks * 4;
                    smSFB[ks][c] = static_cast<uint32_t>(__ldg(p + 0))
                                 | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                                 | (((ks < 4) ? static_cast<uint32_t>(__ldg(p + 2)) : 127u) << 16)
                                 | (((ks < 4) ? static_cast<uint32_t>(__ldg(p + 3)) : 127u) << 24);
                }
            }
        }
        for (int r = tid; r < M_TILE; r += THREADS) {
            if (r < m_valid) {
                const uint8_t* p0_a = act_scale + static_cast<size_t>(base_row + r) * K_BLKS;
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint8_t* p = p0_a + ks * 4;
                    uint32_t lo16 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)));
                    uint32_t hi16 = (ks < 4) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + 2))) : 0x7F7Fu;
                    smSFA[ks][r] = lo16 | (hi16 << 16);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) smSFA[ks][r] = 0x7F7F7F7Fu;
            }
        }

        float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni)
                d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

        const int m_sub_act = min(M_SUB, max(0, (m_valid - wm + 15) >> 4));
        const bool warp_active = (m_sub_act > 0);

        auto compute_kb = [&](auto kb_tag, const uint4* smA_c, const uint4* smB_c,
                              int ks_idx, const uint32_t* sfb_pk) {
            constexpr int kb_in = decltype(kb_tag)::value;
            uint32_t b0[N_SUB], b1[N_SUB];
            if constexpr (!USE_LDMAT) {
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    const int col = wn + ni * 8 + g;
                    const int swb = kb_in ^ ((col >> 1) & 3);
                    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB_c[col * 4 + swb]);
                    const uint32_t pk = __byte_perm(
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)),
                        0x5410u);
                    dev_expand_8fp4_to_mxf8f6f4_b(pk, b0[ni], b1[ni]);
                }
            } else {
                const int b_row_off = (kb_in * 2 + b_ldm_kh) * N_TILE + b_ldm_col0;
                dev_ldmatrix_b4x16_x4_mxfp4(b0[0], b1[0], b0[1], b1[1], &smB_c[b_row_off]);
                dev_ldmatrix_b4x16_x4_mxfp4(b0[2], b1[2], b0[3], b1[3], &smB_c[b_row_off + 16]);
            }
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) if (mi < m_sub_act) {
                uint32_t a0, a1, a2, a3;
                const int ar = wm + mi * 16 + a_lane_r;
                const int ac = kb_in * 2 + a_lane_c;
                dev_ldmatrix_x4(a0, a1, a2, a3, &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                const int r0 = wm + mi * 16 + g;
                const uint32_t sfa_pk = smSFA[ks_idx][(t & 1) ? (r0 + 8) : r0];
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(
                        d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                        a0, a1, a2, a3, b0[ni], b1[ni], sfa_pk, sfb_pk[ni]);
                }
            }
        };

        commit_b_sts(0, 0);
        dev_cp_async_wait0();
        __syncthreads();

        int cur = 0;
        #pragma unroll 1
        for (int ks_step = 0; ks_step < 5; ++ks_step) {
            const int nxt = cur ^ 1;
            if (ks_step + 1 < 5) issue_cp(nxt, ks_step + 1);
            if (warp_active) {
                const uint4* smA_c = smA_base + cur * (M_TILE * 8);
                const uint4* smB_c = smB_base + cur * B_STAGE_U4;
                uint32_t sfb_pk[N_SUB];
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) sfb_pk[ni] = smSFB[ks_step][wn + ni * 8 + g];
                compute_kb(std::integral_constant<int, 0>{}, smA_c, smB_c, ks_step, sfb_pk);
                compute_kb(std::integral_constant<int, 1>{}, smA_c, smB_c, ks_step, sfb_pk);
                if (ks_step < 4) {
                    compute_kb(std::integral_constant<int, 2>{}, smA_c, smB_c, ks_step, sfb_pk);
                    compute_kb(std::integral_constant<int, 3>{}, smA_c, smB_c, ks_step, sfb_pk);
                }
            }
            if (ks_step + 1 < 5) {
                commit_b_sts(nxt, ks_step + 1);
                dev_cp_async_wait0();
                __syncthreads();
            }
            cur = nxt;
        }
        __syncthreads();

        // Ticket-ordered exact ascending-slot epilogue with batched fence.acq_rel.gpu!
        const int dst_stride     = (out_row_stride > 0) ? out_row_stride : N;
        const int cyc_stride     = nt_group * N_TILE;
        const int cyc_col        = loc_in_grp * N_TILE;
        const uint32_t tk_base   = INPLACE_DST ? 0u : static_cast<uint32_t>(g_idx * 6);
        const bool is_last_g_loc = INPLACE_DST ? true : ((nt_loc + nt_group) >= nt_per_band);
        const int tk_stride      = INPLACE_DST ? nt_per_band : nt_group;
        const int tk_col         = INPLACE_DST ? nt_loc : loc_in_grp;

        constexpr int CHUNK_ROWS = M_SUB * 16;
        constexpr int R_STEPS    = (CHUNK_ROWS + WARPS - 1) / WARPS;
        constexpr int F4_PER_ROW = N_TILE / 4; // 32 (N=128), 40 (N=160), 64 (N=256)

        for (int c_idx = 0; c_idx < M_WARPS; ++c_idx) {
            const int r_base = c_idx * CHUNK_ROWS;
            const int chunk_valid = min(CHUNK_ROWS, max(0, m_valid - r_base));
            if (chunk_valid <= 0) break;

            if (mw == c_idx) {
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int lr0 = mi * 16 + g, lr1 = lr0 + 8;
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int lc = wn + ni * 8 + t * 2, c4 = lc >> 2, sub = lc & 3;
                        if (lr0 < chunk_valid) {
                            *reinterpret_cast<float2*>(&smOut[lr0 * N_TILE + (c4 ^ (lr0 & 7)) * 4 + sub]) = make_float2(d0[mi][ni], d1[mi][ni]);
                        }
                        if (lr1 < chunk_valid) {
                            *reinterpret_cast<float2*>(&smOut[lr1 * N_TILE + (c4 ^ (lr1 & 7)) * 4 + sub]) = make_float2(d2[mi][ni], d3[mi][ni]);
                        }
                    }
                }
            }
            __syncthreads();

            uint32_t rem_mask = 0u;
            #pragma unroll
            for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                if (warp_id + r_step * WARPS < chunk_valid) rem_mask |= (1u << r_step);
            }
            while (rem_mask != 0u) {
                uint32_t rel_mask = 0u;
                uint32_t s5_rel_mask = 0u;
                bool did_any = false;
                #pragma unroll
                for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                    if ((rem_mask & (1u << r_step)) == 0u) continue;
                    const int lr = warp_id + r_step * WARPS;
                    const int tok = sm_tok[r_base + lr];
                    const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                    const uint32_t expected = tk_base + slot;
                    uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * tk_stride + tk_col;

                    int ready = 0;
                    if (lane == 0) ready = (dev_ld_acquire_gpu_u32(tptr) == expected) ? 1 : 0;
                    ready = __shfl_sync(0xFFFFFFFFu, ready, 0);
                    if (!ready) continue;
                    __syncwarp();

                    did_any = true;
                    rem_mask &= ~(1u << r_step);

                    const float4* row_f4 = reinterpret_cast<const float4*>(smOut + lr * N_TILE);
                    float4* dst_f32 = reinterpret_cast<float4*>(
                        moe_out_f32 + static_cast<size_t>(tok) * dst_stride + (col_global - out_col_base));
                    float4* acc_f32 = INPLACE_DST
                        ? dst_f32
                        : reinterpret_cast<float4*>(out_fp32_band + static_cast<size_t>(tok) * cyc_stride + cyc_col);

                    if constexpr (F4_PER_ROW == 64) {
                        // 2x MLP: issue both 16B loads per lane before FP32 add+store!
                        const int i0 = lane;
                        const int i1 = lane + 32;
                        float4 v0 = row_f4[i0 ^ (lr & 7)];
                        float4 v1 = row_f4[i1 ^ (lr & 7)];
                        if (slot == 0u) {
                            if (shared_in_band) {
                                const uint64_t spol = INPLACE_DST ? el : ef;
                                const float4 s0 = dev_ld_f4_cg_pol(dst_f32 + i0, spol);
                                const float4 s1 = dev_ld_f4_cg_pol(dst_f32 + i1, spol);
                                v0.x = __fadd_rn(s0.x, v0.x); v0.y = __fadd_rn(s0.y, v0.y);
                                v0.z = __fadd_rn(s0.z, v0.z); v0.w = __fadd_rn(s0.w, v0.w);
                                v1.x = __fadd_rn(s1.x, v1.x); v1.y = __fadd_rn(s1.y, v1.y);
                                v1.z = __fadd_rn(s1.z, v1.z); v1.w = __fadd_rn(s1.w, v1.w);
                            } else if (shared_out != nullptr) {
                                const float4* sh_base = reinterpret_cast<const float4*>(
                                    shared_out + static_cast<size_t>(tok) * N + col_global);
                                const float4 s0 = dev_ld_f4_cg_pol(sh_base + i0, ef);
                                const float4 s1 = dev_ld_f4_cg_pol(sh_base + i1, ef);
                                v0.x = __fadd_rn(s0.x, v0.x); v0.y = __fadd_rn(s0.y, v0.y);
                                v0.z = __fadd_rn(s0.z, v0.z); v0.w = __fadd_rn(s0.w, v0.w);
                                v1.x = __fadd_rn(s1.x, v1.x); v1.y = __fadd_rn(s1.y, v1.y);
                                v1.z = __fadd_rn(s1.z, v1.z); v1.w = __fadd_rn(s1.w, v1.w);
                            }
                            dev_st_f4_cg_pol(acc_f32 + i0, v0, el);
                            dev_st_f4_cg_pol(acc_f32 + i1, v1, el);
                        } else if (slot < 5u) {
                            float4 a0 = dev_ld_f4_cg_pol(acc_f32 + i0, el);
                            float4 a1 = dev_ld_f4_cg_pol(acc_f32 + i1, el);
                            a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                            a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                            a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                            a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                            dev_st_f4_cg_pol(acc_f32 + i0, a0, el);
                            dev_st_f4_cg_pol(acc_f32 + i1, a1, el);
                        } else {
                            const uint64_t rpol = is_last_g_loc ? ef : el;
                            float4 a0 = dev_ld_f4_cg_pol(acc_f32 + i0, rpol);
                            float4 a1 = dev_ld_f4_cg_pol(acc_f32 + i1, rpol);
                            a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                            a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                            a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                            a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                            dev_st_f4_cg_pol(dst_f32 + i0, a0, ef);
                            dev_st_f4_cg_pol(dst_f32 + i1, a1, ef);
                        }
                    } else {
                        auto do_f4 = [&](int idx) {
                            float4 v = row_f4[idx ^ (lr & 7)];
                            if (slot == 0u) {
                                if (shared_in_band) {
                                    const float4 s = dev_ld_f4_cg_pol(dst_f32 + idx, INPLACE_DST ? el : ef);
                                    v.x = __fadd_rn(s.x, v.x); v.y = __fadd_rn(s.y, v.y);
                                    v.z = __fadd_rn(s.z, v.z); v.w = __fadd_rn(s.w, v.w);
                                } else if (shared_out != nullptr) {
                                    const float4* sh_base = reinterpret_cast<const float4*>(
                                        shared_out + static_cast<size_t>(tok) * N + col_global);
                                    const float4 s = dev_ld_f4_cg_pol(sh_base + idx, ef);
                                    v.x = __fadd_rn(s.x, v.x); v.y = __fadd_rn(s.y, v.y);
                                    v.z = __fadd_rn(s.z, v.z); v.w = __fadd_rn(s.w, v.w);
                                }
                                dev_st_f4_cg_pol(acc_f32 + idx, v, el);
                            } else if (slot < 5u) {
                                float4 a = dev_ld_f4_cg_pol(acc_f32 + idx, el);
                                a.x = __fadd_rn(a.x, v.x); a.y = __fadd_rn(a.y, v.y);
                                a.z = __fadd_rn(a.z, v.z); a.w = __fadd_rn(a.w, v.w);
                                dev_st_f4_cg_pol(acc_f32 + idx, a, el);
                            } else {
                                float4 a = dev_ld_f4_cg_pol(acc_f32 + idx, is_last_g_loc ? ef : el);
                                a.x = __fadd_rn(a.x, v.x); a.y = __fadd_rn(a.y, v.y);
                                a.z = __fadd_rn(a.z, v.z); a.w = __fadd_rn(a.w, v.w);
                                dev_st_f4_cg_pol(dst_f32 + idx, a, ef);
                            }
                        };
                        do_f4(lane);
                        if constexpr (F4_PER_ROW == 40) {
                            if (lane < 8) do_f4(lane + 32);
                        }
                    }

                    if (slot < 5u) {
                        rel_mask |= (1u << r_step);
                    } else {
                        if (is_last_g_loc) {
                            if (lane == 0) *tptr = 0u;
                        } else {
                            s5_rel_mask |= (1u << r_step);
                        }
                    }
                }
                if (rel_mask != 0u) {
                    dev_fence_acq_rel_gpu();
                    __syncwarp();
                    if (lane == 0) {
                        #pragma unroll
                        for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                            if (rel_mask & (1u << r_step)) {
                                const int lr = warp_id + r_step * WARPS;
                                const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                                uint32_t* tptr = ticket_band + static_cast<size_t>(sm_tok[r_base + lr]) * tk_stride + tk_col;
                                dev_st_release_gpu_u32(tptr, tk_base + slot + 1u);
                            }
                        }
                    }
                }
                if (s5_rel_mask != 0u) {
                    __syncwarp();
                    if (lane == 0) {
                        #pragma unroll
                        for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                            if (s5_rel_mask & (1u << r_step)) {
                                const int lr = warp_id + r_step * WARPS;
                                uint32_t* tptr = ticket_band + static_cast<size_t>(sm_tok[r_base + lr]) * tk_stride + tk_col;
                                dev_st_release_gpu_u32(tptr, tk_base + 6u);
                            }
                        }
                    }
                }
                if (!did_any) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    __nanosleep(64u);
#endif
                }
            }
            __syncthreads();
        }
    }
}
