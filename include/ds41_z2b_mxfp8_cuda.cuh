#pragma once

// ============================================================================
// include/ds41_z2b_mxfp8_cuda.cuh — Blackwell sm_121a Lossless 0-ULP Z2B-MXFP8
//   Decode GEMM (M = 1..64+), PDL Prologue (M <= 16), & GPU Round-Trip Verifier
//
// Guarantees:
//   - STRICT 0-ULP BIT-EXACT parity with `rt_linear_mxfp8_tc_decode_p12_kernel`
//     (exact sequential kb = 0 .. K/32 - 1 `mma.m16n8k32.e4m3.e4m3.ue8m0` chain,
//     ZERO split-K rounding divergence!).
//   - STRICT 0-ULP batch invariance (`M = 1 == M = 6 == M = 16 == M = 48 == M = 64`).
//   - Blackwell `sm_121a` PDL (`griddepcontrol.wait` / `launch_dependents`)
//     compiled IN strictly for `M <= 16` and compiled OUT for `M >= 17`.
//   - Zero-scratch on-the-fly GPU round-trip verifier (`verify_z2b_roundtrip_gpu`)
//     failing closed on any 1-bit mismatch.
//   - Immune to CUDA 13.0 sm_121a ptxas hinted-cp.async bug (uses unhinted
//     `cp.async.ca` / `cp.async.cg` and `ld.global.L1::no_allocate.L2::cache_hint`).
// ============================================================================

#include "ds41_cuda_primitives.cuh"
#include "ds41_z2b_mxfp8.hpp"
#include "ds41_wormhole_roce.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#ifdef __CUDACC__
#include <cuda/atomic>
#endif

#include <cstdint>
#include <cstring>
#include <utility>

namespace ds41::z2b {

// Escape bulk-preload SMEM thresholds (words per warp)
static constexpr uint32_t kBulkRowTileSmallWords = 640u;   // 2.6 KiB/warp -> wq_b, wo_b, idx_wq_b, shared_w2
static constexpr uint32_t kBulkRowTileLargeWords = 1600u;  // 6.4 KiB/warp -> wo_a, wq_a+wkv, shared_w1/w3
static constexpr uint32_t kBulkGroupMaxWords     = 448u;   // 1.8 KiB/warp (4 groups/tile -> covers K <= 5120!)
static constexpr uint32_t kCoop4MaxGroupPanels   = 20u;    // 3*20*512B = 30 KiB stage (1-pass, 2 CTAs/SM @ 100 KiB!)

// ============================================================================
// Blackwell sm_121a PTX Primitives
// ============================================================================
namespace ptx {

// Local variant: non-volatile asm lets ptxas hoist/merge createpolicy across Z2B inner loops.
__device__ __forceinline__ uint64_t evict_first_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_evict_v4(const void* p, uint64_t pol) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
#else
    (void)pol;
    v = *reinterpret_cast<const uint4*>(p);
#endif
    return v;
}

__device__ __forceinline__ uint2 ld_evict_v2(const void* p, uint64_t pol) {
    uint2 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(pol));
#else
    (void)pol;
    v = *reinterpret_cast<const uint2*>(p);
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_evict_u32(const void* p, uint64_t pol) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(p), "l"(pol));
#else
    (void)pol;
    v = *reinterpret_cast<const uint32_t*>(p);
#endif
    return v;
}

__device__ __forceinline__ void cp_async_ca_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;" :: "n"(N_WAIT) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(uint16_t(0)), "h"(uint16_t(0)),
          "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0))
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

template <typename... ExpTypes, typename... ActTypes>
inline cudaError_t launch_pdl_if(
    bool enable_pdl, dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
    void (*kernel)(ExpTypes...), ActTypes&&... args
) {
    if (enable_pdl) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = grid;
        cfg.blockDim         = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream           = stream;
        cfg.attrs            = &attr;
        cfg.numAttrs         = 1u;
        return cudaLaunchKernelEx(&cfg, kernel, std::forward<ActTypes>(args)...);
    }
    kernel<<<grid, block, smem, stream>>>(std::forward<ActTypes>(args)...);
    return cudaPeekAtLastError();
}

template <typename KernelFn>
inline void prefer_max_shared(KernelFn* fn, size_t max_dyn_smem = 0u) {
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (max_dyn_smem > 48u * 1024u) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(max_dyn_smem));
    }
}

}  // namespace ptx

// ============================================================================
// Device Escape Readers, Panel Loaders & Fast MMA Helpers
// ============================================================================
namespace dev {

static constexpr uint32_t kFullMask = 0xFFFFFFFFu;

// A warp/CTA barrier publishes all producers to lane 0. The acq_rel chain
// joins those publications at the final leader. A second warp barrier must
// precede cooperative reads of other CTAs' scratch. Reuse is stream ordered.
__device__ __forceinline__ bool last_arrival(uint32_t* counter, uint32_t expected) {
    ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_device> ctr(*counter);
    if (ctr.fetch_add(1u, ::cuda::memory_order_acq_rel) + 1u != expected) return false;
    ctr.store(0u, ::cuda::memory_order_relaxed);
    return true;
}

struct BulkEscReader {
    uint32_t* sm;

    __device__ __forceinline__ void issue(
        uint32_t* buf, const uint32_t* esc, uint32_t b0, uint32_t b1, uint32_t lane, uint64_t pol
    ) {
        const uint32_t n = b1 - b0;
        if (n == 0u) {
            sm = buf;
            if (lane < 3u) sm[lane] = 0u;
            ptx::cp_async_commit();
            return;
        }
        const uint32_t origin = b0 & ~3u;
        const uint32_t span   = b1 - origin;
        sm = buf + (b0 - origin);
        for (uint32_t base = 0u; base < span; base += 512u) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t i = base + lane * 4u + j * 128u;
                if (i + 4u <= span) {
                    ptx::cp_async_ca_16b(buf + i, esc + origin + i);
                }
            }
        }
        ptx::cp_async_commit();
        if (lane < 3u) {
            const uint32_t tail = (span & ~3u) + lane;
            if (tail < span) buf[tail] = ptx::ld_evict_u32(esc + origin + tail, pol);
            buf[span + lane] = 0u;
        }
    }

    template <int N_WAIT = 0>
    __device__ __forceinline__ void join() const {
        ptx::cp_async_wait<N_WAIT>();
        __syncwarp();
    }

    __device__ __forceinline__ void bits64(uint32_t pos, uint32_t& lo, uint32_t& hi) const {
        const uint32_t i = pos >> 5u;
        const uint32_t a = sm[i];
        const uint32_t b = sm[i + 1u];
        const uint32_t c = sm[i + 2u];
        lo = funnel_r(a, b, pos & 31u);
        hi = funnel_r(b, c, pos & 31u);
    }

    __device__ __forceinline__ void advance(uint32_t, uint32_t, uint64_t) {}
};

struct RingEscReader {
    uint32_t*       sm;
    const uint32_t* g;
    uint32_t        n;
    uint32_t        win;
    uint32_t        pf0;
    uint32_t        pf1;

    __device__ __forceinline__ uint32_t fetch(uint32_t w, uint32_t lane, uint64_t pol) const {
        const uint32_t i = w * kRingWinWords + lane;
        return (i < n) ? ptx::ld_evict_u32(g + i, pol) : 0u;
    }

    __device__ __forceinline__ void begin(
        uint32_t* ring, const uint32_t* esc, uint32_t b0, uint32_t b1, uint32_t lane, uint64_t pol
    ) {
        sm  = ring;
        g   = esc + b0;
        n   = b1 - b0;
        win = 0u;
        uint32_t init_w[kRingWindows];
#pragma unroll
        for (uint32_t w = 0u; w < kRingWindows; ++w) init_w[w] = fetch(w, lane, pol);
        pf0 = fetch(kRingWindows, lane, pol);
        pf1 = fetch(kRingWindows + 1u, lane, pol);
#pragma unroll
        for (uint32_t w = 0u; w < kRingWindows; ++w) sm[w * kRingWinWords + lane] = init_w[w];
        __syncwarp();
    }

    __device__ __forceinline__ void bits64(uint32_t pos, uint32_t& lo, uint32_t& hi) const {
        const uint32_t q  = pos >> 5u;
        const uint32_t w0 = sm[q & (kRingWords - 1u)];
        const uint32_t w1 = sm[(q + 1u) & (kRingWords - 1u)];
        const uint32_t w2 = sm[(q + 2u) & (kRingWords - 1u)];
        lo = funnel_r(w0, w1, pos & 31u);
        hi = funnel_r(w1, w2, pos & 31u);
    }

    __device__ __forceinline__ void advance(uint32_t cur, uint32_t lane, uint64_t pol) {
        if ((cur / kRingWinBits) <= win) return;
        __syncwarp();
        do {
            sm[(win & (kRingWindows - 1u)) * kRingWinWords + lane] = pf0;
            pf0 = pf1;
            pf1 = fetch(win + kRingWindows + 2u, lane, pol);
            win++;
        } while ((cur / kRingWinBits) > win);
        __syncwarp();
    }
};

__device__ __forceinline__ void warp_scan_pair(
    uint32_t c0, uint32_t c1, bool valid1,
    uint32_t& cur, uint32_t& pos0, uint32_t& pos1
) {
    const uint32_t a = esc_count(c0);
    const uint32_t b = valid1 ? esc_count(c1) : 0u;
    const uint32_t v = a | (b << 16u);
    uint32_t sum = v;
#pragma unroll
    for (uint32_t d = 1u; d <= 16u; d <<= 1u) {
        asm("{ .reg .pred pr; .reg .b32 tmp;\n"
            "  shfl.sync.up.b32 tmp|pr, %0, %1, 0, 0xffffffff;\n"
            "  @pr add.u32 %0, %0, tmp; }"
            : "+r"(sum) : "r"(d));
    }
    const uint32_t pre = sum - v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t tot = __reduce_add_sync(kFullMask, v);
#else
    const uint32_t tot = __shfl_sync(kFullMask, sum, 31);
#endif
    pos0 = cur + 4u * (pre & 0xFFFFu);
    cur += 4u * (tot & 0xFFFFu);
    pos1 = cur + 4u * (pre >> 16u);
    cur += 4u * (tot >> 16u);
}

struct PanelPairRegs {
    uint2    x0, x1;
    uint32_t c0, c1;

    __device__ __forceinline__ void load_fast_weft(
        const uint32_t* rpan, uint32_t p, uint32_t lane, uint64_t pol
    ) {
        const uint32_t* pair = rpan + static_cast<size_t>(p) * kPanelWords;
        const uint4 a = ptx::ld_evict_v4(pair + 4u * lane, pol);
        const uint2 b = ptx::ld_evict_v2(pair + kPairPlane1WordOff + 2u * lane, pol);
        x0 = make_uint2(a.x, a.y);
        x1 = make_uint2(a.z, a.w);
        c0 = b.x;
        c1 = b.y;
    }

    template <bool WEFT, bool FAST_B32 = false>
    __device__ __forceinline__ void load(
        const uint32_t* rpan, uint32_t p, uint32_t pend, uint32_t P_total, uint32_t lane, uint64_t pol
    ) {
        if constexpr (FAST_B32 && WEFT) {
            load_fast_weft(rpan, p, lane, pol);
            return;
        }
        if constexpr (WEFT) {
            if (p + 1u < pend && p + 1u < P_total) {
                load_fast_weft(rpan, p, lane, pol);
                return;
            }
        }
        if (p < pend) {
            const uint32_t* rec0 = rpan + static_cast<size_t>(p) * kPanelWords;
            x0 = ptx::ld_evict_v2(rec0 + 2u * lane, pol);
            c0 = ptx::ld_evict_u32(rec0 + kPlane1WordOff + lane, pol);
        } else {
            x0 = make_uint2(0u, 0u);
            c0 = 0u;
        }
        if (p + 1u < pend) {
            const uint32_t* rec1 = rpan + static_cast<size_t>(p + 1u) * kPanelWords;
            x1 = ptx::ld_evict_v2(rec1 + 2u * lane, pol);
            c1 = ptx::ld_evict_u32(rec1 + kPlane1WordOff + lane, pol);
        } else {
            x1 = make_uint2(0u, 0u);
            c1 = 0u;
        }
    }

    template <bool FAST_B32 = false, class EscReader>
    __device__ __forceinline__ void decode(
        EscReader& es, uint32_t& cur, bool valid1, uint32_t t0, uint32_t lane, uint64_t pol,
        Words4& w0, Words4& w1
    ) const {
        const bool v1 = FAST_B32 ? true : valid1;
        uint32_t pos0 = 0u, pos1 = 0u;
        warp_scan_pair(c0, c1, v1, cur, pos0, pos1);
        uint32_t lo0, hi0;
        es.bits64(pos0, lo0, hi0);
        w0 = lane_decode_prism(x0.x, x0.y, c0, lo0, hi0, t0);
        if (v1) {
            uint32_t lo1, hi1;
            es.bits64(pos1, lo1, hi1);
            w1 = lane_decode_prism(x1.x, x1.y, c1, lo1, hi1, t0);
        }
        es.advance(cur, lane, pol);
    }
};

// Load 4 consecutive UE8M0 weight scales for panel pair (p, p+1) in one packed uint32_t!
template <bool FAST_B32 = false>
__device__ __forceinline__ uint32_t load_sfb4(
    const uint8_t* sb_row, uint32_t sbase, uint32_t scale_mode, uint32_t p, bool valid1
) {
    if constexpr (FAST_B32) {
        return __ldg(reinterpret_cast<const uint32_t*>(sb_row + 2u * p));
    }
    if (scale_mode == static_cast<uint32_t>(ScaleMode::PerRowBlock32Delta4)) {
        const uint32_t d0 = __ldg(sb_row + p);
        const uint32_t s0 = sbase + (d0 & 15u);
        const uint32_t s1 = sbase + (d0 >> 4u);
        if (!valid1) return s0 | (s1 << 8u);
        const uint32_t d1 = __ldg(sb_row + p + 1u);
        const uint32_t s2 = sbase + (d1 & 15u);
        const uint32_t s3 = sbase + (d1 >> 4u);
        return s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
    }
    if (valid1 && ((reinterpret_cast<uintptr_t>(sb_row + 2u * p) & 3u) == 0u)) {
        return __ldg(reinterpret_cast<const uint32_t*>(sb_row + 2u * p));
    }
    const uint32_t lo = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sb_row + 2u * p)));
    if (!valid1) return lo;
    const uint32_t hi = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sb_row + 2u * p + 2u)));
    return lo | (hi << 16u);
}

template <bool FAST_B32 = false>
__device__ __forceinline__ uint32_t load_sfa4(const uint8_t* srowa, uint32_t p, bool slive, bool valid1) {
    if constexpr (FAST_B32) {
        return slive ? __ldg(reinterpret_cast<const uint32_t*>(srowa + 2u * p)) : 0x7F7F7F7Fu;
    }
    if (!slive) return 0x7F7F7F7Fu;
    if (valid1 && ((reinterpret_cast<uintptr_t>(srowa + 2u * p) & 3u) == 0u)) {
        return __ldg(reinterpret_cast<const uint32_t*>(srowa + 2u * p));
    }
    const uint32_t lo = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(srowa + 2u * p)));
    if (!valid1) return lo | 0x7F7F0000u;
    const uint32_t hi = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(srowa + 2u * p + 2u)));
    return lo | (hi << 16u);
}

// Fast per-warp MMA helper specialized on M_LE_8 and FAST_B32 (zero runtime branches in K-loop!).
template <bool M_LE_8, bool FAST_B32 = false>
struct MmaCtxSmall {
    const uint8_t* arow0;
    const uint8_t* arow1;
    const uint8_t* srowa;
    const uint8_t* sb_row;
    uint32_t       sbase;
    uint32_t       scale_mode;
    bool           live0;
    bool           live1;
    bool           slive;

    __device__ __forceinline__ void setup(
        const uint8_t* A_fp8, const uint8_t* A_scale, const Z2bView& W,
        uint32_t m_cta, uint32_t m_valid, uint32_t n_global,
        uint32_t a_stride, uint32_t gl_a_off, uint32_t lane
    ) {
        const uint32_t g  = lane >> 2u;
        const uint32_t t  = lane & 3u;
        const bool odd    = (lane & 1u) != 0u;
        const uint32_t P  = W.K >> 6u;
        const uint32_t KB = W.K >> 5u;
        live0 = (g < m_valid);
        live1 = (!M_LE_8) && (g + 8u < m_valid);
        slive = M_LE_8 ? (live0 && !odd) : (odd ? live1 : live0);
        const uint32_t r0 = m_cta + (live0 ? g : 0u);
        const uint32_t r1 = M_LE_8 ? 0u : (m_cta + (live1 ? (g + 8u) : 0u));
        arow0 = A_fp8 + static_cast<size_t>(r0) * a_stride + gl_a_off + 4u * t;
        arow1 = M_LE_8 ? nullptr : (A_fp8 + static_cast<size_t>(r1) * a_stride + gl_a_off + 4u * t);
        srowa = A_scale + static_cast<size_t>(M_LE_8 ? r0 : (odd ? r1 : r0)) * (a_stride >> 5u) + (gl_a_off >> 5u);
        scale_mode = W.scale_mode;
        if constexpr (FAST_B32) {
            sb_row = W.scale + static_cast<size_t>(n_global >> 5u) * KB;
            sbase  = 0u;
        } else if (W.scale_mode == static_cast<uint32_t>(ScaleMode::Block32x32Raw8)) {
            sb_row = W.scale + static_cast<size_t>(n_global >> 5u) * KB;
            sbase  = 0u;
        } else if (W.scale_mode == static_cast<uint32_t>(ScaleMode::PerRowBlock32Delta4)) {
            sb_row = W.scale + static_cast<size_t>(n_global + g) * P;
            sbase  = static_cast<uint32_t>(__ldg(W.rbase + n_global + g));
        } else {
            sb_row = W.scale + static_cast<size_t>(n_global + g) * KB;
            sbase  = 0u;
        }
    }

    __device__ __forceinline__ void apply_pair(
        float (&c)[4], const Words4& w0, const Words4& w1, uint32_t p, bool valid1
    ) const {
        const bool v1       = FAST_B32 ? true : valid1;
        const uint32_t sfa4 = load_sfa4<FAST_B32>(srowa, p, slive, v1);
        const uint32_t sfb4 = load_sfb4<FAST_B32>(sb_row, sbase, scale_mode, p, v1);
        const uint8_t* p0   = arow0 + p * 64u;
        if constexpr (M_LE_8) {
            const uint32_t a0_0 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 +  0u)) : 0u;
            const uint32_t a2_0 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 + 16u)) : 0u;
            ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0_0, 0u, a2_0, 0u, w0.x, w0.y,
                                         (sfa4 >> 0u) & 255u, (sfb4 >> 0u) & 255u);
            const uint32_t a0_1 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 + 32u)) : 0u;
            const uint32_t a2_1 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 + 48u)) : 0u;
            ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0_1, 0u, a2_1, 0u, w0.z, w0.w,
                                         (sfa4 >> 8u) & 255u, (sfb4 >> 8u) & 255u);
            if (v1) {
                const uint32_t a0_2 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 + 64u)) : 0u;
                const uint32_t a2_2 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 + 80u)) : 0u;
                ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0_2, 0u, a2_2, 0u, w1.x, w1.y,
                                             (sfa4 >> 16u) & 255u, (sfb4 >> 16u) & 255u);
                const uint32_t a0_3 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 + 96u)) : 0u;
                const uint32_t a2_3 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 + 112u)) : 0u;
                ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0_3, 0u, a2_3, 0u, w1.z, w1.w,
                                             (sfa4 >> 24u) & 255u, (sfb4 >> 24u) & 255u);
            }
        } else {
            const uint8_t* p1 = arow1 + p * 64u;
            const uint32_t a0_0 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 +  0u)) : 0u;
            const uint32_t a1_0 = live1 ? __ldg(reinterpret_cast<const uint32_t*>(p1 +  0u)) : 0u;
            const uint32_t a2_0 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 + 16u)) : 0u;
            const uint32_t a3_0 = live1 ? __ldg(reinterpret_cast<const uint32_t*>(p1 + 16u)) : 0u;
            ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0_0, a1_0, a2_0, a3_0, w0.x, w0.y,
                                         (sfa4 >> 0u) & 255u, (sfb4 >> 0u) & 255u);
            const uint32_t a0_1 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 + 32u)) : 0u;
            const uint32_t a1_1 = live1 ? __ldg(reinterpret_cast<const uint32_t*>(p1 + 32u)) : 0u;
            const uint32_t a2_1 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 + 48u)) : 0u;
            const uint32_t a3_1 = live1 ? __ldg(reinterpret_cast<const uint32_t*>(p1 + 48u)) : 0u;
            ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0_1, a1_1, a2_1, a3_1, w0.z, w0.w,
                                         (sfa4 >> 8u) & 255u, (sfb4 >> 8u) & 255u);
            if (v1) {
                const uint32_t a0_2 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 +  64u)) : 0u;
                const uint32_t a1_2 = live1 ? __ldg(reinterpret_cast<const uint32_t*>(p1 +  64u)) : 0u;
                const uint32_t a2_2 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 +  80u)) : 0u;
                const uint32_t a3_2 = live1 ? __ldg(reinterpret_cast<const uint32_t*>(p1 +  80u)) : 0u;
                ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0_2, a1_2, a2_2, a3_2, w1.x, w1.y,
                                             (sfa4 >> 16u) & 255u, (sfb4 >> 16u) & 255u);
                const uint32_t a0_3 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 +  96u)) : 0u;
                const uint32_t a1_3 = live1 ? __ldg(reinterpret_cast<const uint32_t*>(p1 +  96u)) : 0u;
                const uint32_t a2_3 = live0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 + 112u)) : 0u;
                const uint32_t a3_3 = live1 ? __ldg(reinterpret_cast<const uint32_t*>(p1 + 112u)) : 0u;
                ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0_3, a1_3, a2_3, a3_3, w1.z, w1.w,
                                             (sfa4 >> 24u) & 255u, (sfb4 >> 24u) & 255u);
            }
        }
    }
};

template <bool OUT_BF16, bool M_LE_8 = false>
__device__ __forceinline__ void store_tile16(
    void* C_out, const float (&c)[4],
    uint32_t m_cta, uint32_t m_valid, uint32_t n_col,
    uint32_t c_row_stride, uint32_t g_c_col_off, uint32_t g
) {
    if (g < m_valid) {
        const size_t off = static_cast<size_t>(m_cta + g) * c_row_stride + g_c_col_off + n_col;
        if constexpr (OUT_BF16) {
            *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(C_out) + off) =
                __floats2bfloat162_rn(c[0], c[1]);
        } else {
            float* dst = static_cast<float*>(C_out) + off;
            dst[0] = c[0];
            dst[1] = c[1];
        }
    }
    if constexpr (!M_LE_8) {
        if (g + 8u < m_valid) {
            const size_t off = static_cast<size_t>(m_cta + g + 8u) * c_row_stride + g_c_col_off + n_col;
            if constexpr (OUT_BF16) {
                *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(C_out) + off) =
                    __floats2bfloat162_rn(c[2], c[3]);
            } else {
                float* dst = static_cast<float*>(C_out) + off;
                dst[0] = c[2];
                dst[1] = c[3];
            }
        }
    }
}

__device__ __forceinline__ bool wait_direct_mr_1wave_credit_cta(
    const ds41::wormhole::WormholeEpilogueSink& wh_sink
) {
    if (!wh_sink.direct_mr_1wave) return true;
    if (wh_sink.ring_ctrl == nullptr || wh_sink.ring_ds == nullptr) return false;
    __shared__ int sm_ok;
    if (threadIdx.x < 32u) {
        const uint64_t next_seq = wh_sink.ring_ds->gpu_seq_counter + 1ull;
        const bool ok = ds41::comm::ds41_ring_wait_send_credit_multi_cta_warp_device(
            wh_sink.ring_ctrl, wh_sink.ring_ds, next_seq);
        if (threadIdx.x == 0u) sm_ok = ok ? 1 : 0;
    }
    __syncthreads();
    return sm_ok != 0;
}

template <bool OUT_BF16, bool M_LE_8 = false>
__device__ __forceinline__ void store_tile16_wh(
    void* C_out, const float (&c)[4],
    uint32_t m_cta, uint32_t m_valid, uint32_t M_total, uint32_t n_col,
    uint32_t c_row_stride, uint32_t g_c_col_off, uint32_t g,
    const ds41::wormhole::WormholeEpilogueSink& wh_sink
) {
    if constexpr (!OUT_BF16) {
        if (wh_sink.direct_mr_1wave && wh_sink.ring_ctrl != nullptr && wh_sink.ring_ds != nullptr && wh_sink.wave_sync != nullptr) {
            if (wh_sink.ring_ds->fault_cached == 0u) {
                const uint64_t next_seq = wh_sink.ring_ds->gpu_seq_counter + 1ull;
                const uint32_t sidx = ds41::comm::ring_slot_index(next_seq, wh_sink.ring_ds->initial_seq);
                float* tx_dst = reinterpret_cast<float*>(wh_sink.ring_ds->tx_buf[sidx]);
                if (g < m_valid) {
                    const size_t off = static_cast<size_t>(m_cta + g) * static_cast<size_t>(c_row_stride) + g_c_col_off + n_col;
                    __stcg(tx_dst + off,     c[0]);
                    __stcg(tx_dst + off + 1, c[1]);
                }
                if constexpr (!M_LE_8) {
                    if (g + 8u < m_valid) {
                        const size_t off = static_cast<size_t>(m_cta + g + 8u) * static_cast<size_t>(c_row_stride) + g_c_col_off + n_col;
                        __stcg(tx_dst + off,     c[2]);
                        __stcg(tx_dst + off + 1, c[3]);
                    }
                }
            }
            return;
        }
        if (wh_sink.ring_ctrl != nullptr && wh_sink.ring_ds != nullptr && wh_sink.wave_sync != nullptr) {
            if (wh_sink.ring_ds->fault_cached == 0u) {
                float* tx_dst = reinterpret_cast<float*>(wh_sink.ring_ds->tx_buf[wh_sink.ring_ds->active_slot_idx]);
                const bool high_m_lay = (wh_sink.tx_layout == ds41::wormhole::WormholeTxLayout::WAVE_SUBQ_MAJOR);
                if (g < m_valid) {
                    const size_t off = high_m_lay
                        ? ds41::wormhole::wormhole_tx_index_high_m(static_cast<int>(M_total), static_cast<int>(m_cta + g), static_cast<int>(n_col))
                        : ds41::wormhole::wormhole_tx_index_low_m(static_cast<int>(M_total), static_cast<int>(m_cta + g), static_cast<int>(n_col));
                    tx_dst[off]     = c[0];
                    tx_dst[off + 1] = c[1];
                }
                if constexpr (!M_LE_8) {
                    if (g + 8u < m_valid) {
                        const size_t off = high_m_lay
                            ? ds41::wormhole::wormhole_tx_index_high_m(static_cast<int>(M_total), static_cast<int>(m_cta + g + 8u), static_cast<int>(n_col))
                            : ds41::wormhole::wormhole_tx_index_low_m(static_cast<int>(M_total), static_cast<int>(m_cta + g + 8u), static_cast<int>(n_col));
                        tx_dst[off]     = c[2];
                        tx_dst[off + 1] = c[3];
                    }
                }
            }
            return;
        }
    }
    store_tile16<OUT_BF16, M_LE_8>(C_out, c, m_cta, m_valid, n_col, c_row_stride, g_c_col_off, g);
}

__device__ __forceinline__ void signal_wormhole_cta_done(
    const ds41::wormhole::WormholeEpilogueSink& wh_sink,
    uint32_t n_cta_base,
    uint32_t M_total = 0u,
    uint32_t c_row_stride = 0u
) {
    if (wh_sink.wave_sync == nullptr) return;
    if (wh_sink.direct_mr_1wave) {
        if (wh_sink.ring_ctrl == nullptr || wh_sink.ring_ds == nullptr) return;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0u) {
            const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x) *
                                        static_cast<uint32_t>(gridDim.y) *
                                        static_cast<uint32_t>(gridDim.z);
            uint32_t prev = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev) : "l"(&wh_sink.wave_sync->direct_mr_cta_done) : "memory");
#else
            prev = atomicAdd(&wh_sink.wave_sync->direct_mr_cta_done, 1u);
#endif
            if (prev + 1u == total_ctas) {
                wh_sink.wave_sync->direct_mr_cta_done = 0u;
                (void)ds41::comm::ds41_ring_signal_ready_device(
                    wh_sink.ring_ctrl, wh_sink.direct_mr_op,
                    static_cast<uint64_t>(M_total) * static_cast<uint64_t>(c_row_stride),
                    static_cast<uint32_t>(sizeof(float)), wh_sink.direct_mr_flags,
                    wh_sink.ring_ds, /*skip_ctrl_fault_check=*/true);
            }
        }
        return;
    }
    const int wave = static_cast<int>(n_cta_base) / ds41::wormhole::kWormholeWaveCols;
    const uint32_t expected_wave_ctas =
        (static_cast<uint32_t>(gridDim.x) >> 2) * static_cast<uint32_t>(gridDim.y);
    if (wh_sink.ring_ctrl != nullptr && wh_sink.ring_ds != nullptr) {
        if (wh_sink.ring_ds->fault_cached != 0u) return;
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0u) {
            const uint32_t prev = atomicAdd(&wh_sink.wave_sync->wob_wave_done[wave], 1u);
            if (prev + 1u == expected_wave_ctas) {
                wh_sink.wave_sync->wob_wave_done[wave] = 0u;
                __threadfence_system();
                ds41::comm::ds41_st_rel_sys_u64(
                    &wh_sink.ring_ctrl->slots[wh_sink.ring_ds->active_slot_idx].gpu_wave_ready_seq[wave].seq,
                    wh_sink.ring_ds->active_seq);
            }
        }
    } else {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0u) {
            const uint32_t prev = atomicAdd(&wh_sink.wave_sync->shared_wave_ctas[wave], 1u);
            if (prev + 1u == expected_wave_ctas) {
                wh_sink.wave_sync->shared_wave_ctas[wave] = 0u;
                const uint32_t next_ep = wh_sink.wave_sync->shared_wave_ready[wave] + 1u;
                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&wh_sink.wave_sync->shared_wave_ready[wave]), "r"(next_ep) : "memory");
                #else
                __threadfence();
                wh_sink.wave_sync->shared_wave_ready[wave] = next_ep;
                #endif
            }
        }
    }
}

__device__ __forceinline__ void signal_done_flag_cta(
    uint32_t* done_arrive_ctr,
    uint32_t* done_flag
) {
    if (done_flag == nullptr || done_arrive_ctr == nullptr) return;
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0u) {
        const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x) *
                                    static_cast<uint32_t>(gridDim.y) *
                                    static_cast<uint32_t>(gridDim.z);
        if (atomicAdd(done_arrive_ctr, 1u) + 1u == total_ctas) {
            *done_arrive_ctr = 0u;
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(done_flag), "r"(1u) : "memory");
            #else
            __threadfence();
            *done_flag = 1u;
            #endif
        }
    }
}

using ds41::prim::ue8m0_from_amax_fp8;
using ds41::prim::ue8m0_to_inv_float;
using ds41::prim::float_to_fp8_e4m3;

template <bool M_LE_8 = false>
__device__ __forceinline__ void store_tile16_rope_bf16(
    __nv_bfloat16* C_out, const float (&c)[4],
    uint32_t m_cta, uint32_t m_valid, uint32_t n_col,
    uint32_t c_row_stride, uint32_t g_c_col_off, uint32_t g,
    const int32_t* positions, const float* freqs32, uint32_t head_dim
) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(c[0], c[1]);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(c[2], c[3]);
    const uint32_t dim_in_head = n_col & (head_dim - 1u);
    if (dim_in_head >= head_dim - 64u) {
        const float fr = __ldg(freqs32 + ((dim_in_head - (head_dim - 64u)) >> 1u));
        if (g < m_valid) {
            float sn, cs;
            ds41::prim::sincosf_exact_nostack(static_cast<float>(__ldg(positions + m_cta + g)) * fr, &sn, &cs);
            const float2 v = __bfloat1622float2(b0);
            b0 = __floats2bfloat162_rn(__fmaf_rn(cs, v.x, -__fmul_rn(sn, v.y)),
                                       __fmaf_rn(cs, v.y,  __fmul_rn(sn, v.x)));
        }
        if constexpr (!M_LE_8) {
            if (g + 8u < m_valid) {
                float sn, cs;
                ds41::prim::sincosf_exact_nostack(static_cast<float>(__ldg(positions + m_cta + g + 8u)) * fr, &sn, &cs);
                const float2 v = __bfloat1622float2(b1);
                b1 = __floats2bfloat162_rn(__fmaf_rn(cs, v.x, -__fmul_rn(sn, v.y)),
                                           __fmaf_rn(cs, v.y,  __fmul_rn(sn, v.x)));
            }
        }
    }
    if (g < m_valid) {
        *reinterpret_cast<__nv_bfloat162*>(
            C_out + static_cast<size_t>(m_cta + g) * c_row_stride + g_c_col_off + n_col) = b0;
    }
    if constexpr (!M_LE_8) {
        if (g + 8u < m_valid) {
            *reinterpret_cast<__nv_bfloat162*>(
                C_out + static_cast<size_t>(m_cta + g + 8u) * c_row_stride + g_c_col_off + n_col) = b1;
        }
    }
}

}  // namespace dev

// ============================================================================
// Kernel 1: Fast Zero-Split-K Z2B-MXFP8 Decode (M <= 16, Specialized M <= 8, PDL!)
//   - FMT=2 (WEFT + Block32x32Raw8 + even P + 4B-aligned A_scale): ZERO runtime
//     scale_mode / alignment / valid1 branches in the inner K-loop!
//   - Load-before-MMA hides panel DRAM latency behind Tensor Core MMA!
//   - WN = 1 (32T/CTA, OCC = 16 -> 16-20 warps/SM, zero CTA barrier, minimal SMEM).
// ============================================================================
template <bool OUT_BF16, int WN, bool M_LE_8, bool USE_PDL, int ESC_MODE, int FMT>
__global__ __launch_bounds__(WN * 32, (WN == 1 ? 16 : (WN == 2 ? 8 : 4)))
void z2b_mxfp8_decode_seq16_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    Z2bView W,
    void* __restrict__ C_out,
    uint32_t M,
    uint32_t N_per_group,
    uint32_t a_row_stride,
    uint32_t a_group_off,
    uint32_t c_row_stride,
    uint32_t c_group_off,
    ds41::wormhole::WormholeEpilogueSink wh_sink = {},
    const int32_t* __restrict__ positions = nullptr,
    const float* __restrict__ freqs32 = nullptr,
    uint32_t rope_head_dim = 0u
) {
    constexpr bool WEFT     = (FMT != 0);
    constexpr bool FAST_B32 = (FMT == 2);
    constexpr uint32_t kSmemStride =
        (ESC_MODE == 0) ? (kBulkRowTileSmallWords + 8u)
                        : ((ESC_MODE == 1) ? (kBulkRowTileLargeWords + 8u) : kRingWords);

    __shared__ alignas(16) uint32_t sm_esc[WN][kSmemStride];

    const uint32_t gl    = static_cast<uint32_t>(blockIdx.z);
    const uint32_t m_cta = static_cast<uint32_t>(blockIdx.y) * 16u;
    const uint32_t n_cta_base = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(WN) * 8u;
    if (m_cta >= M) {
        if constexpr (USE_PDL) {
            ptx::pdl_wait();
        }
        if (n_cta_base < N_per_group || wh_sink.direct_mr_1wave) {
            dev::signal_wormhole_cta_done(wh_sink, n_cta_base, M, c_row_stride);
        }
        if constexpr (USE_PDL) {
            ptx::pdl_launch_dependents();
        }
        return;
    }
    const uint32_t m_valid = min(16u, M - m_cta);

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;

    const uint32_t n_local = (static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(WN) + warp) * 8u;
    if (n_local >= N_per_group) {
        if constexpr (USE_PDL) {
            ptx::pdl_wait();
            ptx::pdl_launch_dependents();
        }
        return;
    }

    const uint32_t n_global = gl * N_per_group + n_local;
    const uint32_t r8       = n_global >> 3u;
    const uint32_t P        = W.K >> 6u;
    const uint64_t pol      = ptx::evict_first_pol();

    const uint32_t* rpan = W.panels + static_cast<size_t>(r8) * P * kPanelWords;
    const uint32_t  g0   = r8 * kGroupsPerRowTile;

    dev::MmaCtxSmall<M_LE_8, FAST_B32> mm;
    mm.setup(A_fp8, A_scale, W, m_cta, m_valid, n_global, a_row_stride, gl * a_group_off, lane);

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (ESC_MODE == 0 || ESC_MODE == 1) {
        // Issue ALL immutable weight & escape loads BEFORE pdl_wait()!
        const uint32_t b0 = __ldg(W.boff + g0);
        const uint32_t b1 = __ldg(W.boff + g0 + 1u);
        const uint32_t b2 = __ldg(W.boff + g0 + 2u);
        const uint32_t b3 = __ldg(W.boff + g0 + 3u);
        const uint32_t b4 = __ldg(W.boff + g0 + 4u);

        dev::BulkEscReader es;
        es.issue(sm_esc[warp], W.esc, b0, b4, lane, pol);

        dev::PanelPairRegs pr0, pr1;
        pr0.template load<WEFT, FAST_B32>(rpan, 0u, P, P, lane, pol);
        if (2u < P) pr1.template load<WEFT, FAST_B32>(rpan, 2u, P, P, lane, pol);

        // Pass 15S RIDES EARLY_PDL: overlap escape cp.async wait with pdl_wait()!
        if constexpr (USE_PDL) ptx::pdl_wait();
        es.join<0>();

        const uint32_t pairs = P >> 1u;
        const uint32_t ge1   = ((pairs * 1u) >> 2u) << 1u;
        const uint32_t ge2   = ((pairs * 2u) >> 2u) << 1u;
        const uint32_t ge3   = ((pairs * 3u) >> 2u) << 1u;
        const uint32_t off1  = 32u * (b1 - b0);
        const uint32_t off2  = 32u * (b2 - b0);
        const uint32_t off3  = 32u * (b3 - b0);

        uint32_t cur = 0u;
        for (uint32_t p = 0u; p < P; p += 4u) {
            {
                if (p == ge1) cur = off1;
                if (p == ge2) cur = off2;
                if (p == ge3) cur = off3;
                const bool v1 = FAST_B32 ? true : (p + 1u < P);
                Words4 w0, w1;
                pr0.template decode<FAST_B32>(es, cur, v1, W.t0, lane, pol, w0, w1);
                if (p + 4u < P) pr0.template load<WEFT, FAST_B32>(rpan, p + 4u, P, P, lane, pol);
                mm.apply_pair(c, w0, w1, p, v1);
            }
            if (p + 2u < P) {
                const uint32_t q = p + 2u;
                if (q == ge1) cur = off1;
                if (q == ge2) cur = off2;
                if (q == ge3) cur = off3;
                const bool v1 = FAST_B32 ? true : (q + 1u < P);
                Words4 w0, w1;
                pr1.template decode<FAST_B32>(es, cur, v1, W.t0, lane, pol, w0, w1);
                if (q + 4u < P) pr1.template load<WEFT, FAST_B32>(rpan, q + 4u, P, P, lane, pol);
                mm.apply_pair(c, w0, w1, q, v1);
            }
        }
    } else {
        // Unbounded 1 KiB SMEM ring buffer fallback
        bool pdl_waited = false;
        for (uint32_t g_in = 0u; g_in < kGroupsPerRowTile; ++g_in) {
            uint32_t p0, p1;
            group_panels(P, g_in, p0, p1);
            if (p0 >= p1) continue;
            const uint32_t b0 = __ldg(W.boff + g0 + g_in);
            const uint32_t b1 = __ldg(W.boff + g0 + g_in + 1u);
            dev::PanelPairRegs pr0, pr1;
            pr0.template load<WEFT, FAST_B32>(rpan, p0, p1, P, lane, pol);
            if (p0 + 2u < p1) pr1.template load<WEFT, FAST_B32>(rpan, p0 + 2u, p1, P, lane, pol);
            dev::RingEscReader es;
            es.begin(sm_esc[warp], W.esc, b0, b1, lane, pol);
            if constexpr (USE_PDL) {
                if (!pdl_waited) {
                    ptx::pdl_wait();
                    pdl_waited = true;
                }
            }
            uint32_t cur = 0u;
            for (uint32_t p = p0; p < p1; p += 4u) {
                {
                    const bool v1 = FAST_B32 ? true : (p + 1u < p1);
                    Words4 w0, w1;
                    pr0.template decode<FAST_B32>(es, cur, v1, W.t0, lane, pol, w0, w1);
                    if (p + 4u < p1) pr0.template load<WEFT, FAST_B32>(rpan, p + 4u, p1, P, lane, pol);
                    mm.apply_pair(c, w0, w1, p, v1);
                }
                if (p + 2u < p1) {
                    const uint32_t q = p + 2u;
                    const bool v1 = FAST_B32 ? true : (q + 1u < p1);
                    Words4 w0, w1;
                    pr1.template decode<FAST_B32>(es, cur, v1, W.t0, lane, pol, w0, w1);
                    if (q + 4u < p1) pr1.template load<WEFT, FAST_B32>(rpan, q + 4u, p1, P, lane, pol);
                    mm.apply_pair(c, w0, w1, q, v1);
                }
            }
        }
        if constexpr (USE_PDL) {
            if (!pdl_waited) ptx::pdl_wait();
        }
    }

    if constexpr (USE_PDL) {
        if (wh_sink.wave_sync == nullptr) ptx::pdl_launch_dependents();
    }

    if constexpr (!OUT_BF16) {
        if (wh_sink.direct_mr_1wave) (void)dev::wait_direct_mr_1wave_credit_cta(wh_sink);
    }
    dev::store_tile16_wh<OUT_BF16, M_LE_8>(
        C_out, c, m_cta, m_valid, M, n_local + 2u * t, c_row_stride, gl * c_group_off, g, wh_sink);
    if (wh_sink.wave_sync != nullptr) {
        dev::signal_wormhole_cta_done(wh_sink, n_cta_base, M, c_row_stride);
        if constexpr (USE_PDL) ptx::pdl_launch_dependents();
    }
}

// ============================================================================
// Kernel 2: 1-Pass 4-Warp Cooperative Zero-Split-K Decode (M <= 16, Small-N)
//   Upgraded with M_LE_8 + FAST_B32 specialization + load-before-MMA!
//   With 100 KiB SMEM carveout: 2 CTAs/SM -> 1 wave for shared_w1/w3 & wq_a+wkv_shard.
// ============================================================================
template <bool OUT_BF16, bool M_LE_8, bool USE_PDL, int FMT>
__global__ __launch_bounds__(128, 2)
void z2b_mxfp8_decode_coop4_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    Z2bView W,
    void* __restrict__ C_out,
    uint32_t M,
    uint32_t N_per_group,
    uint32_t a_row_stride,
    uint32_t a_group_off,
    uint32_t c_row_stride,
    uint32_t c_group_off,
    uint32_t stage_stride_panels,
    ds41::wormhole::WormholeEpilogueSink wh_sink = {}
) {
    constexpr bool WEFT     = (FMT != 0);
    constexpr bool FAST_B32 = (FMT == 2);
    __shared__ alignas(16) uint32_t sm_esc[kGroupsPerRowTile][kBulkGroupMaxWords + 8u];
    extern __shared__ uint4 sm_stage[];

    const uint32_t gl    = static_cast<uint32_t>(blockIdx.z);
    const uint32_t m_cta = static_cast<uint32_t>(blockIdx.y) * 16u;
    const uint32_t n_local = static_cast<uint32_t>(blockIdx.x) * 8u;
    if (m_cta >= M) {
        if constexpr (USE_PDL) ptx::pdl_wait();
        if (n_local < N_per_group || wh_sink.direct_mr_1wave) {
            dev::signal_wormhole_cta_done(wh_sink, n_local, M, c_row_stride);
        }
        if constexpr (USE_PDL) ptx::pdl_launch_dependents();
        return;
    }
    const uint32_t m_valid = min(16u, M - m_cta);

    if (n_local >= N_per_group) {
        if constexpr (USE_PDL) ptx::pdl_wait();
        if (wh_sink.direct_mr_1wave) dev::signal_wormhole_cta_done(wh_sink, n_local, M, c_row_stride);
        if constexpr (USE_PDL) ptx::pdl_launch_dependents();
        return;
    }

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;

    const uint32_t n_global = gl * N_per_group + n_local;
    const uint32_t r8       = n_global >> 3u;
    const uint32_t P        = W.K >> 6u;
    const uint64_t pol      = ptx::evict_first_pol();
    const uint32_t* rpan    = W.panels + static_cast<size_t>(r8) * P * kPanelWords;
    const uint32_t  grp     = r8 * kGroupsPerRowTile + warp;

    uint32_t p0 = 0u, p1 = 0u;
    group_panels(P, warp, p0, p1);

    dev::BulkEscReader es;
    dev::PanelPairRegs pr0, pr1;
    if (p0 < p1) {
        es.issue(sm_esc[warp], W.esc, __ldg(W.boff + grp), __ldg(W.boff + grp + 1u), lane, pol);
        pr0.template load<WEFT, FAST_B32>(rpan, p0, p1, P, lane, pol);
        if (p0 + 2u < p1) pr1.template load<WEFT, FAST_B32>(rpan, p0 + 2u, p1, P, lane, pol);
        es.join<0>();
    }

    dev::MmaCtxSmall<M_LE_8, FAST_B32> mm{};
    if (warp == 0u) {
        mm.setup(A_fp8, A_scale, W, m_cta, m_valid, n_global, a_row_stride, gl * a_group_off, lane);
    }

    if constexpr (USE_PDL) {
        if (warp == 0u) ptx::pdl_wait();
    }

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (p0 < p1) {
        uint32_t cur = 0u;
        uint4* my_stage = (warp > 0u) ? (sm_stage + static_cast<size_t>(warp - 1u) * stage_stride_panels * 32u) : nullptr;
        for (uint32_t p = p0; p < p1; p += 4u) {
            {
                const bool v1 = FAST_B32 ? true : (p + 1u < p1);
                Words4 w0, w1;
                pr0.template decode<FAST_B32>(es, cur, v1, W.t0, lane, pol, w0, w1);
                if (p + 4u < p1) pr0.template load<WEFT, FAST_B32>(rpan, p + 4u, p1, P, lane, pol);
                if (warp == 0u) {
                    mm.apply_pair(c, w0, w1, p, v1);
                } else {
                    my_stage[static_cast<size_t>(p - p0) * 32u + lane] = make_uint4(w0.x, w0.y, w0.z, w0.w);
                    if (v1) {
                        my_stage[static_cast<size_t>(p + 1u - p0) * 32u + lane] = make_uint4(w1.x, w1.y, w1.z, w1.w);
                    }
                }
            }
            if (p + 2u < p1) {
                const uint32_t q = p + 2u;
                const bool v1 = FAST_B32 ? true : (q + 1u < p1);
                Words4 w0, w1;
                pr1.template decode<FAST_B32>(es, cur, v1, W.t0, lane, pol, w0, w1);
                if (q + 4u < p1) pr1.template load<WEFT, FAST_B32>(rpan, q + 4u, p1, P, lane, pol);
                if (warp == 0u) {
                    mm.apply_pair(c, w0, w1, q, v1);
                } else {
                    my_stage[static_cast<size_t>(q - p0) * 32u + lane] = make_uint4(w0.x, w0.y, w0.z, w0.w);
                    if (v1) {
                        my_stage[static_cast<size_t>(q + 1u - p0) * 32u + lane] = make_uint4(w1.x, w1.y, w1.z, w1.w);
                    }
                }
            }
        }
    }

    if constexpr (USE_PDL) {
        if (warp != 0u) ptx::pdl_wait();
    }
    __syncthreads();

    if (warp == 0u) {
#pragma unroll
        for (uint32_t wi = 1u; wi < kGroupsPerRowTile; ++wi) {
            uint32_t gp0 = 0u, gp1 = 0u;
            group_panels(P, wi, gp0, gp1);
            const uint4* stg = sm_stage + static_cast<size_t>(wi - 1u) * stage_stride_panels * 32u;
            for (uint32_t p = gp0; p < gp1; p += 2u) {
                const bool v1 = FAST_B32 ? true : (p + 1u < gp1);
                const uint4 a = stg[static_cast<size_t>(p - gp0) * 32u + lane];
                const uint4 b = v1 ? stg[static_cast<size_t>(p + 1u - gp0) * 32u + lane] : make_uint4(0u, 0u, 0u, 0u);
                mm.apply_pair(c, Words4{a.x, a.y, a.z, a.w}, Words4{b.x, b.y, b.z, b.w}, p, v1);
            }
        }
    }

    if constexpr (USE_PDL) {
        if (wh_sink.wave_sync == nullptr) ptx::pdl_launch_dependents();
    }
    if constexpr (!OUT_BF16) {
        if (wh_sink.direct_mr_1wave) (void)dev::wait_direct_mr_1wave_credit_cta(wh_sink);
    }
    if (warp == 0u) {
        dev::store_tile16_wh<OUT_BF16, M_LE_8>(
            C_out, c, m_cta, m_valid, M, n_local + 2u * t, c_row_stride, gl * c_group_off, g, wh_sink);
    }
    if (wh_sink.wave_sync != nullptr) {
        dev::signal_wormhole_cta_done(wh_sink, n_local, M, c_row_stride);
        if constexpr (USE_PDL) ptx::pdl_launch_dependents();
    }
}

// ============================================================================
// Kernel 3: All-Warp Shared-A Z2B-MXFP8 Decode
//   - T_M == 1 (M = 9..16): supports optional USE_PDL (pdl_wait after weight preload!).
//   - T_M == 2..4 (M >= 17): PDL STRICTLY COMPILED OUT (static_assert enforced!).
//   - 100% of warps decode their own Z2B row-tiles in registers in parallel
//     (ZERO idle warps, ZERO smB staging!).
//   - All WN warps share double-buffered swizzled smA[2][T_M*16][8] (128-bit
//     cp.async.cg + cp_async_wait<1>() + ldmatrix.x4).
//   - Load-before-MMA hides Z2B DRAM reads behind all T_M * 4 MMAs!
//   - STRICT 0-ULP BIT-EXACT parity with rt_linear_mxfp8_tc_decode_p12_kernel!
// ============================================================================
template <bool OUT_BF16, int WN, int T_M, int ESC_MODE_W, int FMT, bool USE_PDL = false>
__global__ __launch_bounds__(WN * 32, (WN == 1 ? 8 : (WN == 2 ? 8 : 2)))
void z2b_mxfp8_decode_wide_allwarp_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    Z2bView W,
    void* __restrict__ C_out,
    uint32_t M,
    uint32_t N_per_group,
    uint32_t a_row_stride,
    uint32_t a_group_off,
    uint32_t c_row_stride,
    uint32_t c_group_off,
    ds41::wormhole::WormholeEpilogueSink wh_sink = {},
    const int32_t* __restrict__ positions = nullptr,
    const float* __restrict__ freqs32 = nullptr,
    uint32_t rope_head_dim = 0u,
    uint8_t* __restrict__ C_fp8_out = nullptr,
    uint8_t* __restrict__ C_sc_out = nullptr,
    uint32_t* __restrict__ done_arrive_ctr = nullptr,
    uint32_t* __restrict__ done_flag = nullptr
) {
    static_assert(T_M >= 1 && T_M <= 4);
    static_assert(!USE_PDL || T_M == 1, "PDL must be compiled OUT for M >= 17 (T_M >= 2)");
    constexpr bool WEFT     = (FMT != 0);
    constexpr bool FAST_B32 = (FMT == 2);
    constexpr int M_TILE    = T_M * 16;
    constexpr int THREADS   = WN * 32;
    constexpr int K_BLKS    = 4;
    constexpr int K_U4      = 8;
    constexpr uint32_t kEscStride =
        (ESC_MODE_W == 0) ? (kBulkRowTileSmallWords + 8u)
                          : ((ESC_MODE_W == 1) ? (kBulkRowTileLargeWords + 8u) : kRingWords);

    __shared__ alignas(16) union {
        uint4         smA[2][M_TILE][K_U4];
        __nv_bfloat16 smC_bf[M_TILE][WN * 8];
    } sm_io;
    auto& smA = sm_io.smA;
    __shared__             uint8_t  smSFA[2][M_TILE][K_BLKS];
    __shared__ alignas(16) uint32_t sm_esc[WN][kEscStride];

    const uint32_t gl    = static_cast<uint32_t>(blockIdx.z);
    const uint32_t m_cta = static_cast<uint32_t>(blockIdx.y) * static_cast<uint32_t>(M_TILE);
    const uint32_t n_cta_base = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(WN) * 8u;
    if (m_cta >= M) {
        if constexpr (USE_PDL) ptx::pdl_wait();
        if (n_cta_base < N_per_group || wh_sink.direct_mr_1wave) {
            dev::signal_wormhole_cta_done(wh_sink, n_cta_base, M, c_row_stride);
        }
        dev::signal_done_flag_cta(done_arrive_ctr, done_flag);
        if constexpr (USE_PDL) ptx::pdl_launch_dependents();
        return;
    }
    const uint32_t m_valid = min(static_cast<uint32_t>(M_TILE), M - m_cta);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;

    const uint32_t n_local = (static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(WN) + warp) * 8u;
    const bool     valid_w = (n_local < N_per_group);
    const uint32_t n_global = gl * N_per_group + (valid_w ? n_local : 0u);
    const uint32_t r8       = n_global >> 3u;

    const uint32_t P           = W.K >> 6u;
    const uint32_t KB          = W.K >> 5u;
    const uint32_t a_kb_stride = a_row_stride >> 5u;
    const uint32_t g_a_col_off = gl * a_group_off;
    const uint32_t g_a_kb_off  = g_a_col_off >> 5u;
    const uint64_t pol         = ptx::evict_first_pol();

    if (m_valid < static_cast<uint32_t>(M_TILE)) {
        for (uint32_t u = tid; u < (static_cast<uint32_t>(M_TILE) - m_valid) * K_U4; u += THREADS) {
            const uint32_t r = m_valid + (u >> 3u), c = u & 7u;
            smA[0][r][c] = make_uint4(0u, 0u, 0u, 0u);
            smA[1][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
        for (uint32_t u = tid; u < (static_cast<uint32_t>(M_TILE) - m_valid) * K_BLKS; u += THREADS) {
            const uint32_t r = m_valid + (u >> 2u), s = u & 3u;
            smSFA[0][r][s] = 127u;
            smSFA[1][r][s] = 127u;
        }
    }

    auto issue_smA = [&](uint32_t p, int st) {
        const uint32_t kb0 = p * 2u;
        if constexpr (FAST_B32) {
            for (uint32_t u = tid; u < m_valid * K_U4; u += THREADS) {
                const uint32_t r = u >> 3u, c16 = u & 7u;
                ptx::cp_async_cg_16b(
                    &smA[st][r][c16 ^ (r & 7u)],
                    A_fp8 + static_cast<size_t>(m_cta + r) * a_row_stride + g_a_col_off + kb0 * 32u + c16 * 16u);
            }
            ptx::cp_async_commit();
            for (uint32_t u = tid; u < m_valid * K_BLKS; u += THREADS) {
                const uint32_t r = u >> 2u, s = u & 3u;
                smSFA[st][r][s] = __ldg(A_scale + static_cast<size_t>(m_cta + r) * a_kb_stride + g_a_kb_off + kb0 + s);
            }
        } else {
            const uint32_t rem_p  = min(2u, P - p);
            const uint32_t rem_kb = rem_p * 2u;
            const uint32_t rem_u4 = rem_p * 4u;
            if (rem_p == 2u) {
                for (uint32_t u = tid; u < m_valid * K_U4; u += THREADS) {
                    const uint32_t r = u >> 3u, c16 = u & 7u;
                    ptx::cp_async_cg_16b(
                        &smA[st][r][c16 ^ (r & 7u)],
                        A_fp8 + static_cast<size_t>(m_cta + r) * a_row_stride + g_a_col_off + kb0 * 32u + c16 * 16u);
                }
                ptx::cp_async_commit();
                for (uint32_t u = tid; u < m_valid * K_BLKS; u += THREADS) {
                    const uint32_t r = u >> 2u, s = u & 3u;
                    smSFA[st][r][s] = __ldg(A_scale + static_cast<size_t>(m_cta + r) * a_kb_stride + g_a_kb_off + kb0 + s);
                }
            } else {
                for (uint32_t u = tid; u < m_valid * rem_u4; u += THREADS) {
                    const uint32_t r = u / rem_u4, c16 = u - r * rem_u4;
                    ptx::cp_async_cg_16b(
                        &smA[st][r][c16 ^ (r & 7u)],
                        A_fp8 + static_cast<size_t>(m_cta + r) * a_row_stride + g_a_col_off + kb0 * 32u + c16 * 16u);
                }
                ptx::cp_async_commit();
                for (uint32_t u = tid; u < m_valid * rem_kb; u += THREADS) {
                    const uint32_t r = u / rem_kb, s = u - r * rem_kb;
                    smSFA[st][r][s] = __ldg(A_scale + static_cast<size_t>(m_cta + r) * a_kb_stride + g_a_kb_off + kb0 + s);
                }
            }
        }
    };

    const uint32_t* rpan = W.panels + static_cast<size_t>(r8) * P * kPanelWords;
    const uint32_t  g0   = r8 * kGroupsPerRowTile;

    const uint8_t* sb_row = nullptr;
    uint32_t       sbase  = 0u;
    if constexpr (FAST_B32) {
        sb_row = W.scale + static_cast<size_t>(n_global >> 5u) * KB;
    } else if (W.scale_mode == static_cast<uint32_t>(ScaleMode::Block32x32Raw8)) {
        sb_row = W.scale + static_cast<size_t>(n_global >> 5u) * KB;
    } else if (W.scale_mode == static_cast<uint32_t>(ScaleMode::PerRowBlock32Delta4)) {
        sb_row = W.scale + static_cast<size_t>(n_global + g) * P;
        sbase  = static_cast<uint32_t>(__ldg(W.rbase + n_global + g));
    } else {
        sb_row = W.scale + static_cast<size_t>(n_global + g) * KB;
    }

    using EscT = typename std::conditional<(ESC_MODE_W < 2), dev::BulkEscReader, dev::RingEscReader>::type;
    EscT     es{};
    uint32_t cur = 0u;
    uint32_t ge1 = 0u, ge2 = 0u, ge3 = 0u, off1 = 0u, off2 = 0u, off3 = 0u;
    uint32_t ring_grp = 0u, ring_gp0 = 0u, ring_gp1 = 0u;
    bool     ring_loaded = false;
    dev::PanelPairRegs pr0{}, pr1{};

    if (valid_w) {
        if constexpr (ESC_MODE_W < 2) {
            const uint32_t b0 = __ldg(W.boff + g0);
            const uint32_t b1 = __ldg(W.boff + g0 + 1u);
            const uint32_t b2 = __ldg(W.boff + g0 + 2u);
            const uint32_t b3 = __ldg(W.boff + g0 + 3u);
            const uint32_t b4 = __ldg(W.boff + g0 + 4u);
            es.issue(sm_esc[warp], W.esc, b0, b4, lane, pol);
            const uint32_t pairs = P >> 1u;
            ge1  = ((pairs * 1u) >> 2u) << 1u;
            ge2  = ((pairs * 2u) >> 2u) << 1u;
            ge3  = ((pairs * 3u) >> 2u) << 1u;
            off1 = 32u * (b1 - b0);
            off2 = 32u * (b2 - b0);
            off3 = 32u * (b3 - b0);
        }
        pr0.template load<WEFT, FAST_B32>(rpan, 0u, P, P, lane, pol);
        if (2u < P) pr1.template load<WEFT, FAST_B32>(rpan, 2u, P, P, lane, pol);
    }
    // Pass 15S RIDES EARLY_PDL: overlap escape cp.async DMA with pdl_wait() before reading A!
    if constexpr (USE_PDL) ptx::pdl_wait();
    if (valid_w) {
        if constexpr (ESC_MODE_W < 2) es.template join<0>();
    }
    // Issue smA[0] AFTER esc join<0>() so all subsequent cp.async groups belong strictly to smA!
    issue_smA(0u, 0);

    float c[T_M][4];
#pragma unroll
    for (int ti = 0; ti < T_M; ++ti) c[ti][0] = c[ti][1] = c[ti][2] = c[ti][3] = 0.0f;

    const uint32_t a_lc    = lane >> 4u;
    const uint32_t ar0     = lane & 15u;
    const uint32_t sfa_off = (t & 1u) ? (g + 8u) : g;

    auto decode_and_mma = [&](dev::PanelPairRegs& pr, uint32_t q, int st) {
        if constexpr (ESC_MODE_W < 2) {
            if (q == ge1) cur = off1;
            if (q == ge2) cur = off2;
            if (q == ge3) cur = off3;
        } else {
            if (!ring_loaded || q >= ring_gp1) {
                while (ring_grp < kGroupsPerRowTile) {
                    group_panels(P, ring_grp, ring_gp0, ring_gp1);
                    if (q < ring_gp1) break;
                    ring_grp++;
                }
                const uint32_t grp = g0 + ring_grp;
                es.begin(sm_esc[warp], W.esc, __ldg(W.boff + grp), __ldg(W.boff + grp + 1u), lane, pol);
                cur         = 0u;
                ring_loaded = true;
                ring_grp++;
            }
        }
        const bool v1 = FAST_B32 ? true : (q + 1u < P);
        Words4 w0, w1;
        pr.template decode<FAST_B32>(es, cur, v1, W.t0, lane, pol, w0, w1);
        if (q + 4u < P) pr.template load<WEFT, FAST_B32>(rpan, q + 4u, P, P, lane, pol);

        const uint32_t sfb4 = dev::load_sfb4<FAST_B32>(sb_row, sbase, W.scale_mode, q, v1);
#pragma unroll
        for (int ti = 0; ti < T_M; ++ti) {
            const uint32_t ar    = static_cast<uint32_t>(ti) * 16u + ar0;
            const uint32_t sfa_r = static_cast<uint32_t>(ti) * 16u + sfa_off;
            const uint32_t sfa4  = *reinterpret_cast<const uint32_t*>(&smSFA[st][sfa_r][0]);
            uint32_t a0, a1, a2, a3;
            ptx::ldmatrix_x4(a0, a1, a2, a3, &smA[st][ar][(0u + a_lc) ^ (ar & 7u)]);
            ptx::mma_m16n8k32_e4m3_e4m3(c[ti][0], c[ti][1], c[ti][2], c[ti][3], a0, a1, a2, a3,
                                         w0.x, w0.y, (sfa4 >> 0u) & 255u, (sfb4 >> 0u) & 255u);
            ptx::ldmatrix_x4(a0, a1, a2, a3, &smA[st][ar][(2u + a_lc) ^ (ar & 7u)]);
            ptx::mma_m16n8k32_e4m3_e4m3(c[ti][0], c[ti][1], c[ti][2], c[ti][3], a0, a1, a2, a3,
                                         w0.z, w0.w, (sfa4 >> 8u) & 255u, (sfb4 >> 8u) & 255u);
            if (v1) {
                ptx::ldmatrix_x4(a0, a1, a2, a3, &smA[st][ar][(4u + a_lc) ^ (ar & 7u)]);
                ptx::mma_m16n8k32_e4m3_e4m3(c[ti][0], c[ti][1], c[ti][2], c[ti][3], a0, a1, a2, a3,
                                             w1.x, w1.y, (sfa4 >> 16u) & 255u, (sfb4 >> 16u) & 255u);
                ptx::ldmatrix_x4(a0, a1, a2, a3, &smA[st][ar][(6u + a_lc) ^ (ar & 7u)]);
                ptx::mma_m16n8k32_e4m3_e4m3(c[ti][0], c[ti][1], c[ti][2], c[ti][3], a0, a1, a2, a3,
                                             w1.z, w1.w, (sfa4 >> 24u) & 255u, (sfb4 >> 24u) & 255u);
            }
        }
    };

    for (uint32_t p = 0u; p < P; p += 4u) {
        {
            if (p + 2u < P) {
                issue_smA(p + 2u, 1);
                ptx::cp_async_wait<1>();
            } else {
                ptx::cp_async_wait<0>();
            }
            __syncthreads();
            if (valid_w) decode_and_mma(pr0, p, 0);
            if (p + 2u < P) __syncthreads();
        }
        if (p + 2u < P) {
            const uint32_t q = p + 2u;
            if (q + 2u < P) {
                issue_smA(q + 2u, 0);
                ptx::cp_async_wait<1>();
            } else {
                ptx::cp_async_wait<0>();
            }
            __syncthreads();
            if (valid_w) decode_and_mma(pr1, q, 1);
            if (q + 2u < P) __syncthreads();
        }
    }

    if constexpr (USE_PDL) {
        if (wh_sink.wave_sync == nullptr) ptx::pdl_launch_dependents();
    }
    if constexpr (!OUT_BF16) {
        if (wh_sink.direct_mr_1wave) (void)dev::wait_direct_mr_1wave_credit_cta(wh_sink);
    }
    if constexpr (OUT_BF16 && WN == 4) {
        if (C_fp8_out != nullptr && C_sc_out != nullptr) {
            __syncthreads();
            if (valid_w) {
                const uint32_t lc0 = warp * 8u + 2u * t;
#pragma unroll
                for (int ti = 0; ti < T_M; ++ti) {
                    const uint32_t lr0 = static_cast<uint32_t>(ti) * 16u + g;
                    const uint32_t lr1 = lr0 + 8u;
                    *reinterpret_cast<__nv_bfloat162*>(&sm_io.smC_bf[lr0][lc0]) = __floats2bfloat162_rn(c[ti][0], c[ti][1]);
                    *reinterpret_cast<__nv_bfloat162*>(&sm_io.smC_bf[lr1][lc0]) = __floats2bfloat162_rn(c[ti][2], c[ti][3]);
                }
            }
            __syncthreads();
            const uint32_t c_kb       = c_row_stride >> 5u;
            const uint32_t g_c_col    = gl * c_group_off;
            const uint32_t g_c_kb     = g_c_col >> 5u;
            const uint32_t q_grp      = tid >> 3u;
            const uint32_t q_sub      = tid & 7u;
            const uint32_t num_q_grps = static_cast<uint32_t>(THREADS) >> 3u;
            const unsigned q_mask     = 0xFFu << (tid & 24u);
            for (uint32_t r = q_grp; r < m_valid; r += num_q_grps) {
                const uint32_t gm = m_cta + r;
                const uint2 bv = *reinterpret_cast<const uint2*>(&sm_io.smC_bf[r][q_sub * 4u]);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
                float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 4));
                const uint8_t s = dev::ue8m0_from_amax_fp8(amax);
                const float inv_s = dev::ue8m0_to_inv_float(s);
                const uint32_t q0 = dev::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.x * inv_s)));
                const uint32_t q1 = dev::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.y * inv_s)));
                const uint32_t q2 = dev::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.x * inv_s)));
                const uint32_t q3 = dev::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.y * inv_s)));
                *reinterpret_cast<uint32_t*>(
                    C_fp8_out + static_cast<size_t>(gm) * c_row_stride + g_c_col + n_cta_base + q_sub * 4u) =
                    q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
                if (q_sub == 0u) {
                    C_sc_out[static_cast<size_t>(gm) * c_kb + g_c_kb + (n_cta_base >> 5u)] = s;
                }
            }
            dev::signal_done_flag_cta(done_arrive_ctr, done_flag);
            return;
        }
    }
    if (valid_w) {
#pragma unroll
        for (int ti = 0; ti < T_M; ++ti) {
            const uint32_t gr_base = m_cta + static_cast<uint32_t>(ti) * 16u;
            const uint32_t m_rem   = (gr_base < M) ? min(16u, M - gr_base) : 0u;
            if constexpr (OUT_BF16) {
                if (positions != nullptr && freqs32 != nullptr && rope_head_dim >= 64u) {
                    dev::store_tile16_rope_bf16<false>(
                        static_cast<__nv_bfloat16*>(C_out), c[ti], gr_base, m_rem,
                        n_local + 2u * t, c_row_stride, gl * c_group_off, g,
                        positions, freqs32, rope_head_dim);
                    continue;
                }
            }
            dev::store_tile16_wh<OUT_BF16, false>(
                C_out, c[ti], gr_base, m_rem, M, n_local + 2u * t, c_row_stride, gl * c_group_off, g, wh_sink);
        }
    }
    if (wh_sink.wave_sync != nullptr) {
        dev::signal_wormhole_cta_done(wh_sink, n_cta_base, M, c_row_stride);
        if constexpr (USE_PDL) ptx::pdl_launch_dependents();
    }
    dev::signal_done_flag_cta(done_arrive_ctr, done_flag);
}

// ============================================================================
// Pass 15S Kernel 4: TIDE Shared-smA Z2B-MXFP8 Decode (M = 1..16, 0-ULP!)
//   - Weight-stationary M_TILE = 8 (2 KiB smA!) / 16 with ldmatrix.x4 shared
//     across WN = 4 warps (128T/CTA), RIDES EARLY_PDL, PRISM+WEFT decode!
//   - ODD_P = true handles shared_w2 (K=576, P=9) with zero-branch even pairs
//     + clean 1-panel odd tail + full Wormhole wave sync & dev-flag signaling!
//   - EPILOGUE_MODE = 1 fuses Tail-64 RoPE (wq_b HEAD_DIM=512, idx_wq_b=128)!
// ============================================================================
template <bool OUT_BF16, int WN, int M_TILE, uint32_t ESC_CAP, int OCC,
          bool ODD_P, int EPILOGUE_MODE, int HEAD_DIM, bool USE_PDL>
__global__ __launch_bounds__(WN * 32, OCC)
void z2b_mxfp8_decode_tide_sma_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    Z2bView W,
    void* __restrict__ C_out,
    uint32_t M,
    uint32_t N_per_group,
    uint32_t a_row_stride,
    uint32_t a_group_off,
    uint32_t c_row_stride,
    uint32_t c_group_off,
    const int32_t* __restrict__ positions = nullptr,
    const float* __restrict__ freqs32 = nullptr,
    uint32_t* __restrict__ done_arrive_ctr = nullptr,
    uint32_t* __restrict__ done_flag = nullptr,
    ds41::wormhole::WormholeEpilogueSink wh_sink = {}
) {
    static_assert(M_TILE == 8 || M_TILE == 16);
    constexpr int THREADS = WN * 32;
    constexpr int K_BLKS  = 4;
    constexpr int K_U4    = 8;

    __shared__ alignas(16) uint4    smA[2][M_TILE][K_U4];
    __shared__             uint8_t  smSFA[2][M_TILE][K_BLKS];
    __shared__ alignas(16) uint32_t sm_esc[WN][ESC_CAP + 8u];

    const uint32_t gl      = static_cast<uint32_t>(blockIdx.z);
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;
    const uint32_t n_cta   = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(WN) * 8u;
    const uint32_t n_local = n_cta + warp * 8u;
    const bool valid_w     = (n_local < N_per_group);
    const uint32_t n_global = gl * N_per_group + (valid_w ? n_local : 0u);
    const uint32_t r8       = n_global >> 3u;

    const uint32_t P           = W.K >> 6u;
    const uint32_t P_even      = P & ~1u;
    const uint32_t KB          = W.K >> 5u;
    const uint32_t a_kb_stride = a_row_stride >> 5u;
    const uint32_t g_a_col_off = gl * a_group_off;
    const uint32_t g_a_kb_off  = g_a_col_off >> 5u;
    const uint64_t pol         = ptx::evict_first_pol();
    const uint32_t m_valid     = min(static_cast<uint32_t>(M_TILE), M);

    const uint32_t* rpan   = W.panels + static_cast<size_t>(r8) * P * kPanelWords;
    const uint32_t  g0     = r8 * kGroupsPerRowTile;
    const uint8_t*  sb_row = W.scale + static_cast<size_t>(n_global >> 5u) * KB;

    dev::BulkEscReader es{};
    dev::PanelPairRegs pr0{}, pr1{};
    uint32_t ge1 = 0u, ge2 = 0u, ge3 = 0u, off1 = 0u, off2 = 0u, off3 = 0u;
    if (valid_w) {
        const uint32_t b0 = __ldg(W.boff + g0);
        const uint32_t b1 = __ldg(W.boff + g0 + 1u);
        const uint32_t b2 = __ldg(W.boff + g0 + 2u);
        const uint32_t b3 = __ldg(W.boff + g0 + 3u);
        const uint32_t b4 = __ldg(W.boff + g0 + 4u);
        es.issue(sm_esc[warp], W.esc, b0, b4, lane, pol);
        const uint32_t pairs = P >> 1u;
        ge1  = ((pairs * 1u) >> 2u) << 1u;
        ge2  = ((pairs * 2u) >> 2u) << 1u;
        ge3  = ((pairs * 3u) >> 2u) << 1u;
        off1 = 32u * (b1 - b0);
        off2 = 32u * (b2 - b0);
        off3 = 32u * (b3 - b0);
        if (0u < P_even) pr0.load_fast_weft(rpan, 0u, lane, pol);
        if (2u < P_even) pr1.load_fast_weft(rpan, 2u, lane, pol);
    }

    if (m_valid < static_cast<uint32_t>(M_TILE)) {
        for (uint32_t u = tid; u < (static_cast<uint32_t>(M_TILE) - m_valid) * K_U4; u += THREADS) {
            const uint32_t r = m_valid + (u >> 3u), c = u & 7u;
            smA[0][r][c] = make_uint4(0u, 0u, 0u, 0u);
            smA[1][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
        for (uint32_t u = tid; u < (static_cast<uint32_t>(M_TILE) - m_valid) * K_BLKS; u += THREADS) {
            const uint32_t r = m_valid + (u >> 2u), s = u & 3u;
            smSFA[0][r][s] = 127u;
            smSFA[1][r][s] = 127u;
        }
    }

    if constexpr (USE_PDL) ptx::pdl_wait();
    if (valid_w) es.join<0>();

    auto issue_smA_pair = [&](uint32_t p, int st) {
        const uint32_t kb0 = p * 2u;
        for (uint32_t u = tid; u < m_valid * K_U4; u += THREADS) {
            const uint32_t r = u >> 3u, c16 = u & 7u;
            ptx::cp_async_cg_16b(
                &smA[st][r][c16 ^ (r & 7u)],
                A_fp8 + static_cast<size_t>(r) * a_row_stride + g_a_col_off + kb0 * 32u + c16 * 16u);
        }
        ptx::cp_async_commit();
        for (uint32_t u = tid; u < m_valid * K_BLKS; u += THREADS) {
            const uint32_t r = u >> 2u, s = u & 3u;
            smSFA[st][r][s] = __ldg(A_scale + static_cast<size_t>(r) * a_kb_stride + g_a_kb_off + kb0 + s);
        }
    };
    auto issue_smA_single = [&](uint32_t p, int st) {
        const uint32_t kb0 = p * 2u;
        for (uint32_t u = tid; u < m_valid * 4u; u += THREADS) {
            const uint32_t r = u >> 2u, c16 = u & 3u;
            ptx::cp_async_cg_16b(
                &smA[st][r][c16 ^ (r & 7u)],
                A_fp8 + static_cast<size_t>(r) * a_row_stride + g_a_col_off + kb0 * 32u + c16 * 16u);
        }
        ptx::cp_async_commit();
        for (uint32_t u = tid; u < m_valid * 2u; u += THREADS) {
            const uint32_t r = u >> 1u, s = u & 1u;
            smSFA[st][r][s] = __ldg(A_scale + static_cast<size_t>(r) * a_kb_stride + g_a_kb_off + kb0 + s);
        }
    };

    if (0u < P_even) issue_smA_pair(0u, 0);

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t cur = 0u;
    const uint32_t a_lc  = lane >> 4u;
    const uint32_t ar    = (M_TILE == 8) ? (lane & 7u) : (lane & 15u);
    const uint32_t sfa_r = (M_TILE == 8) ? g : ((t & 1u) ? (g + 8u) : g);

    auto run_pair = [&](dev::PanelPairRegs& pr, uint32_t q, int st) {
        if (q == ge1) cur = off1;
        if (q == ge2) cur = off2;
        if (q == ge3) cur = off3;
        Words4 w0, w1;
        pr.template decode<true>(es, cur, true, W.t0, lane, pol, w0, w1);
        if (q + 4u < P_even) pr.load_fast_weft(rpan, q + 4u, lane, pol);

        uint32_t sfb4;
        if constexpr (!ODD_P) {
            sfb4 = __ldg(reinterpret_cast<const uint32_t*>(sb_row + 2u * q));
        } else {
            const uint32_t lo = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sb_row + 2u * q)));
            const uint32_t hi = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sb_row + 2u * q + 2u)));
            sfb4 = lo | (hi << 16u);
        }
        const uint32_t sfa4 = *reinterpret_cast<const uint32_t*>(&smSFA[st][sfa_r][0]);
        uint32_t a0, a1, a2, a3;
        ptx::ldmatrix_x4(a0, a1, a2, a3, &smA[st][ar][(0u + a_lc) ^ (ar & 7u)]);
        if constexpr (M_TILE == 8) { a1 = 0u; a3 = 0u; }
        ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0, a1, a2, a3, w0.x, w0.y, (sfa4 >> 0u) & 255u, (sfb4 >> 0u) & 255u);
        ptx::ldmatrix_x4(a0, a1, a2, a3, &smA[st][ar][(2u + a_lc) ^ (ar & 7u)]);
        if constexpr (M_TILE == 8) { a1 = 0u; a3 = 0u; }
        ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0, a1, a2, a3, w0.z, w0.w, (sfa4 >> 8u) & 255u, (sfb4 >> 8u) & 255u);
        ptx::ldmatrix_x4(a0, a1, a2, a3, &smA[st][ar][(4u + a_lc) ^ (ar & 7u)]);
        if constexpr (M_TILE == 8) { a1 = 0u; a3 = 0u; }
        ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0, a1, a2, a3, w1.x, w1.y, (sfa4 >> 16u) & 255u, (sfb4 >> 16u) & 255u);
        ptx::ldmatrix_x4(a0, a1, a2, a3, &smA[st][ar][(6u + a_lc) ^ (ar & 7u)]);
        if constexpr (M_TILE == 8) { a1 = 0u; a3 = 0u; }
        ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0, a1, a2, a3, w1.z, w1.w, (sfa4 >> 24u) & 255u, (sfb4 >> 24u) & 255u);
    };

    for (uint32_t p = 0u; p < P_even; p += 4u) {
        {
            const bool has_nxt = (p + 2u < P_even);
            if (has_nxt) { issue_smA_pair(p + 2u, 1); ptx::cp_async_wait<1>(); }
            else if constexpr (ODD_P) { if (P_even < P) { issue_smA_single(P_even, 1); ptx::cp_async_wait<1>(); } else ptx::cp_async_wait<0>(); }
            else { ptx::cp_async_wait<0>(); }
            __syncthreads();
            if (valid_w) run_pair(pr0, p, 0);
            if (has_nxt || (ODD_P && P_even < P)) __syncthreads();
        }
        if (p + 2u < P_even) {
            const uint32_t q = p + 2u;
            const bool has_nxt = (q + 2u < P_even);
            if (has_nxt) { issue_smA_pair(q + 2u, 0); ptx::cp_async_wait<1>(); }
            else if constexpr (ODD_P) { if (P_even < P) { issue_smA_single(P_even, 0); ptx::cp_async_wait<1>(); } else ptx::cp_async_wait<0>(); }
            else { ptx::cp_async_wait<0>(); }
            __syncthreads();
            if (valid_w) run_pair(pr1, q, 1);
            if (has_nxt || (ODD_P && P_even < P)) __syncthreads();
        }
    }
    if constexpr (ODD_P) {
        if (P_even < P) {
            const int st_tail = static_cast<int>((P_even >> 1u) & 1u);
            ptx::cp_async_wait<0>();
            __syncthreads();
            if (valid_w) {
                const uint32_t p = P_even;
                if (p == ge1) cur = off1;
                if (p == ge2) cur = off2;
                if (p == ge3) cur = off3;
                const uint32_t* rec0 = rpan + static_cast<size_t>(p) * kPanelWords;
                const uint2 x0 = ptx::ld_evict_v2(rec0 + 2u * lane, pol);
                const uint32_t c0_w = ptx::ld_evict_u32(rec0 + kPlane1WordOff + lane, pol);
                uint32_t pos0 = 0u, pos1 = 0u;
                dev::warp_scan_pair(c0_w, 0u, false, cur, pos0, pos1);
                uint32_t lo0, hi0;
                es.bits64(pos0, lo0, hi0);
                const Words4 w0 = lane_decode_prism(x0.x, x0.y, c0_w, lo0, hi0, W.t0);
                const uint32_t sfb2 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sb_row + 2u * p)));
                const uint32_t sfa2 = *reinterpret_cast<const uint16_t*>(&smSFA[st_tail][sfa_r][0]);
                uint32_t a0, a1, a2, a3;
                ptx::ldmatrix_x4(a0, a1, a2, a3, &smA[st_tail][ar][(0u + a_lc) ^ (ar & 7u)]);
                if constexpr (M_TILE == 8) { a1 = 0u; a3 = 0u; }
                ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0, a1, a2, a3, w0.x, w0.y, sfa2 & 255u, sfb2 & 255u);
                ptx::ldmatrix_x4(a0, a1, a2, a3, &smA[st_tail][ar][(2u + a_lc) ^ (ar & 7u)]);
                if constexpr (M_TILE == 8) { a1 = 0u; a3 = 0u; }
                ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0, a1, a2, a3, w0.z, w0.w, sfa2 >> 8u, sfb2 >> 8u);
            }
        }
    }

    const bool defer_pdl = (wh_sink.wave_sync != nullptr) || (done_flag != nullptr && done_arrive_ctr != nullptr);
    if constexpr (USE_PDL) {
        if (!defer_pdl) ptx::pdl_launch_dependents();
    }
    if constexpr (!OUT_BF16) {
        if (wh_sink.direct_mr_1wave) (void)dev::wait_direct_mr_1wave_credit_cta(wh_sink);
    }
    if (valid_w) {
        const uint32_t col = n_local + 2u * t;
        if constexpr (EPILOGUE_MODE == 1) {
            dev::store_tile16_rope_bf16<(M_TILE == 8)>(
                static_cast<__nv_bfloat16*>(C_out), c, 0u, m_valid, col,
                c_row_stride, gl * c_group_off, g, positions, freqs32, static_cast<uint32_t>(HEAD_DIM));
        } else {
            dev::store_tile16_wh<OUT_BF16, (M_TILE == 8)>(
                C_out, c, 0u, m_valid, M, col, c_row_stride, gl * c_group_off, g, wh_sink);
        }
    }
    if (wh_sink.wave_sync != nullptr) {
        dev::signal_wormhole_cta_done(wh_sink, n_cta, M, c_row_stride);
    }
    if (done_flag != nullptr && done_arrive_ctr != nullptr) {
        dev::signal_done_flag_cta(done_arrive_ctr, done_flag);
    }
    if constexpr (USE_PDL) {
        if (defer_pdl) ptx::pdl_launch_dependents();
    }
}

// ============================================================================
// Pass 15S Kernel 5: 256-CTA Z2B wo_a + Atomic Last-CTA Block-32 FP8 Quant (M <= 16, 0-ULP!)
//   Eliminates the 64-CTA 1.33-wave tail barrier on GB10 (48 SMs)!
//   Uses a dedicated non-aliasing 64 KiB BF16 scratch + self-resetting blk_arrive_ctr.
// ============================================================================
template <int M_TILE, uint32_t ESC_CAP, int OCC, bool USE_PDL>
__global__ __launch_bounds__(32, OCC)
void z2b_mxfp8_decode_woa_atomic_quant_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    Z2bView W,
    __nv_bfloat16* __restrict__ scratch_bf16,
    uint32_t* __restrict__ blk_arrive_ctr,
    uint8_t* __restrict__ C_fp8_out,
    uint8_t* __restrict__ C_sc_out,
    uint32_t M, uint32_t N_per_group,
    uint32_t a_row_stride, uint32_t a_group_off,
    uint32_t c_row_stride, uint32_t c_group_off
) {
    static_assert(M_TILE == 8 || M_TILE == 16);
    __shared__ alignas(16) uint32_t sm_esc[ESC_CAP + 8u];

    const uint32_t gl      = static_cast<uint32_t>(blockIdx.z);
    const uint32_t lane    = threadIdx.x;
    const uint32_t g       = lane >> 2u;
    const uint32_t t       = lane & 3u;
    const uint32_t n_local = static_cast<uint32_t>(blockIdx.x) * 8u;
    if (n_local >= N_per_group) {
        if constexpr (USE_PDL) { ptx::pdl_wait(); ptx::pdl_launch_dependents(); }
        return;
    }

    const uint32_t n_global = gl * N_per_group + n_local;
    const uint32_t r8       = n_global >> 3u;
    const uint32_t P        = W.K >> 6u;
    const uint64_t pol      = ptx::evict_first_pol();
    const uint32_t* rpan    = W.panels + static_cast<size_t>(r8) * P * kPanelWords;
    const uint32_t  g0      = r8 * kGroupsPerRowTile;

    const uint32_t b0 = __ldg(W.boff + g0);
    const uint32_t b1 = __ldg(W.boff + g0 + 1u);
    const uint32_t b2 = __ldg(W.boff + g0 + 2u);
    const uint32_t b3 = __ldg(W.boff + g0 + 3u);
    const uint32_t b4 = __ldg(W.boff + g0 + 4u);

    dev::BulkEscReader es;
    es.issue(sm_esc, W.esc, b0, b4, lane, pol);
    dev::PanelPairRegs pr0, pr1;
    pr0.load_fast_weft(rpan, 0u, lane, pol);
    if (2u < P) pr1.load_fast_weft(rpan, 2u, lane, pol);

    dev::MmaCtxSmall<(M_TILE == 8), true> mm;
    mm.setup(A_fp8, A_scale, W, 0u, min(16u, M), n_global, a_row_stride, gl * a_group_off, lane);

    if constexpr (USE_PDL) ptx::pdl_wait();
    es.join<0>();

    const uint32_t pairs = P >> 1u;
    const uint32_t ge1   = ((pairs * 1u) >> 2u) << 1u;
    const uint32_t ge2   = ((pairs * 2u) >> 2u) << 1u;
    const uint32_t ge3   = ((pairs * 3u) >> 2u) << 1u;
    const uint32_t off1  = 32u * (b1 - b0);
    const uint32_t off2  = 32u * (b2 - b0);
    const uint32_t off3  = 32u * (b3 - b0);

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t cur = 0u;
    for (uint32_t p = 0u; p < P; p += 4u) {
        {
            if (p == ge1) cur = off1;
            if (p == ge2) cur = off2;
            if (p == ge3) cur = off3;
            Words4 w0, w1;
            pr0.template decode<true>(es, cur, true, W.t0, lane, pol, w0, w1);
            if (p + 4u < P) pr0.load_fast_weft(rpan, p + 4u, lane, pol);
            mm.apply_pair(c, w0, w1, p, true);
        }
        if (p + 2u < P) {
            const uint32_t q = p + 2u;
            if (q == ge1) cur = off1;
            if (q == ge2) cur = off2;
            if (q == ge3) cur = off3;
            Words4 w0, w1;
            pr1.template decode<true>(es, cur, true, W.t0, lane, pol, w0, w1);
            if (q + 4u < P) pr1.load_fast_weft(rpan, q + 4u, lane, pol);
            mm.apply_pair(c, w0, w1, q, true);
        }
    }

    // DRAM weight reads are done. Trigger downstream wo_b across ALL 256 CTAs BEFORE
    // scratch store + atomicAdd + FP8 quant (fixing the old !is_last skip
    // without contending for DRAM during the K-loop).
    if constexpr (USE_PDL) ptx::pdl_launch_dependents();

    const uint32_t col = n_local + 2u * t;
    const uint32_t g_c_col = gl * c_group_off;
    if (mm.live0) {
        *reinterpret_cast<__nv_bfloat162*>(
            scratch_bf16 + static_cast<size_t>(g) * c_row_stride + g_c_col + col) =
            __floats2bfloat162_rn(c[0], c[1]);
    }
    if constexpr (M_TILE > 8) {
        if (mm.live1) {
            *reinterpret_cast<__nv_bfloat162*>(
                scratch_bf16 + static_cast<size_t>(g + 8u) * c_row_stride + g_c_col + col) =
                __floats2bfloat162_rn(c[2], c[3]);
        }
    }

    __syncwarp();
    const uint32_t blk32_global = (gl * N_per_group + n_local) >> 5u;
    const uint32_t blk32_local  = n_local >> 5u;
    int is_last_l0 = 0;
    if (lane == 0u) {
        is_last_l0 = dev::last_arrival(blk_arrive_ctr + blk32_global, 4u) ? 1 : 0;
    }
    const int is_last = __shfl_sync(0xFFFFFFFFu, is_last_l0, 0);
    __syncwarp();
    if (!is_last) return;

    const uint32_t c_kb = c_row_stride >> 5u;
    const uint32_t g_c_kb = g_c_col >> 5u;
    const uint32_t q_grp = lane >> 3u, q_sub = lane & 7u;
    const unsigned q_mask = 0xFFu << (lane & 24u);
    const uint32_t blk_col_base = blk32_local * 32u;
    for (uint32_t r = q_grp; r < M; r += 4u) {
        const uint2 bv = *reinterpret_cast<const uint2*>(
            scratch_bf16 + static_cast<size_t>(r) * c_row_stride + g_c_col + blk_col_base + q_sub * 4u);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 4));
        const uint8_t s = dev::ue8m0_from_amax_fp8(amax);
        const float inv_s = dev::ue8m0_to_inv_float(s);
        const uint32_t q0 = dev::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.x * inv_s)));
        const uint32_t q1 = dev::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.y * inv_s)));
        const uint32_t q2 = dev::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.x * inv_s)));
        const uint32_t q3 = dev::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.y * inv_s)));
        *reinterpret_cast<uint32_t*>(
            C_fp8_out + static_cast<size_t>(r) * c_row_stride + g_c_col + blk_col_base + q_sub * 4u) =
            q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
        if (q_sub == 0u) C_sc_out[static_cast<size_t>(r) * c_kb + g_c_kb + blk32_local] = s;
    }
}

// ============================================================================
// Pass 15S Kernel 6: RIDES Co-Scheduled idx_wq_b (Z2B+RoPE, 128C) + idx_weights_proj (BF16, 32C)
//   160 CTAs in ONE PDL grid (-38.3% on GB10: 30.76 us -> 18.99 us, 0 bit diffs!).
// ============================================================================
template <int M_TILE, uint32_t ESC_CAP, int OCC, bool USE_PDL>
__global__ __launch_bounds__(128, OCC)
void z2b_rides_idx_wqb_plus_iw_kernel(
    const uint8_t* __restrict__ qr_fp8, const uint8_t* __restrict__ qr_sc,
    Z2bView W_idx, __nv_bfloat16* __restrict__ iq_out,
    const int32_t* __restrict__ positions, const float* __restrict__ freqs32,
    const __nv_bfloat16* __restrict__ X_in, const __nv_bfloat16* __restrict__ W_iw,
    float* __restrict__ iw_out, float iw_scale,
    uint32_t M
) {
    constexpr uint32_t N_IDX    = 4096u;
    constexpr uint32_t IDX_CTAS = N_IDX / 32u; // 128
    const uint32_t bid  = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (bid >= IDX_CTAS) {
        const uint32_t n = bid - IDX_CTAS;
        if (n >= 32u) {
            if constexpr (USE_PDL) { ptx::pdl_wait(); ptx::pdl_launch_dependents(); }
            return;
        }
        constexpr int STEP_U4 = 128;
        const int n8 = 5120 >> 3;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W_iw + static_cast<size_t>(n) * 5120);
        const uint4* x_u4 = reinterpret_cast<const uint4*>(X_in);
        __shared__ alignas(16) uint4 smW[2][STEP_U4];
        ptx::cp_async_cg_16b(&smW[0][tid], w_u4 + tid);
        ptx::cp_async_commit();
        if constexpr (USE_PDL) ptx::pdl_wait();

        float acc[M_TILE];
        #pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi) acc[mi] = 0.0f;
        for (int step = 0; step < 5; ++step) {
            const int cur = step & 1, nxt = cur ^ 1;
            if (step + 1 < 5) {
                ptx::cp_async_cg_16b(&smW[nxt][tid], w_u4 + (step + 1) * STEP_U4 + tid);
                ptx::cp_async_commit();
                ptx::cp_async_wait<1>();
            } else {
                ptx::cp_async_wait<0>();
            }
            __syncthreads();
            if (warp == 0u) {
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const uint4 wv = smW[cur][sub * 32 + lane];
                    const int i = step * STEP_U4 + sub * 32 + static_cast<int>(lane);
                    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                    const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
                    #pragma unroll
                    for (int mi = 0; mi < M_TILE; ++mi) {
                        if (mi < static_cast<int>(M)) {
                            const uint4 xv = __ldg(x_u4 + static_cast<size_t>(mi) * n8 + i);
                            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                            acc[mi] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc[mi]));
                            acc[mi] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc[mi]));
                            acc[mi] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc[mi]));
                            acc[mi] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc[mi]));
                        }
                    }
                }
            }
            if (step + 1 < 5) __syncthreads();
        }
        if (warp == 0u) {
            #pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                if (mi < static_cast<int>(M)) {
                    float v = acc[mi];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                    if (lane == 0u) iw_out[static_cast<size_t>(mi) * 32u + n] = v * iw_scale;
                }
            }
        }
        if constexpr (USE_PDL) ptx::pdl_launch_dependents();
        return;
    }

    __shared__ alignas(16) uint4    smA[2][M_TILE][8];
    __shared__             uint8_t  smSFA[2][M_TILE][4];
    __shared__ alignas(16) uint32_t sm_esc[4][ESC_CAP + 8u];
    const uint32_t g = lane >> 2u, t = lane & 3u;
    const uint32_t n_local = bid * 32u + warp * 8u;
    const uint32_t r8      = n_local >> 3u;
    const uint32_t P       = W_idx.K >> 6u;
    const uint32_t KB      = W_idx.K >> 5u;
    const uint64_t pol     = ptx::evict_first_pol();
    const uint32_t m_valid = min(static_cast<uint32_t>(M_TILE), M);
    const uint32_t* rpan   = W_idx.panels + static_cast<size_t>(r8) * P * kPanelWords;
    const uint32_t  g0     = r8 * kGroupsPerRowTile;
    const uint8_t*  sb_row = W_idx.scale + static_cast<size_t>(n_local >> 5u) * KB;

    const uint32_t b0 = __ldg(W_idx.boff + g0), b1 = __ldg(W_idx.boff + g0 + 1u);
    const uint32_t b2 = __ldg(W_idx.boff + g0 + 2u), b3 = __ldg(W_idx.boff + g0 + 3u), b4 = __ldg(W_idx.boff + g0 + 4u);
    dev::BulkEscReader es;
    es.issue(sm_esc[warp], W_idx.esc, b0, b4, lane, pol);
    dev::PanelPairRegs pr0, pr1;
    pr0.load_fast_weft(rpan, 0u, lane, pol);
    if (2u < P) pr1.load_fast_weft(rpan, 2u, lane, pol);

    if (m_valid < static_cast<uint32_t>(M_TILE)) {
        for (uint32_t u = tid; u < (static_cast<uint32_t>(M_TILE) - m_valid) * 8u; u += 128u) {
            const uint32_t r = m_valid + (u >> 3u), c = u & 7u;
            smA[0][r][c] = make_uint4(0u, 0u, 0u, 0u); smA[1][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
        for (uint32_t u = tid; u < (static_cast<uint32_t>(M_TILE) - m_valid) * 4u; u += 128u) {
            const uint32_t r = m_valid + (u >> 2u), s = u & 3u;
            smSFA[0][r][s] = 127u; smSFA[1][r][s] = 127u;
        }
    }
    if constexpr (USE_PDL) ptx::pdl_wait();
    es.join<0>();

    auto issue_smA = [&](uint32_t p, int st) {
        const uint32_t kb0 = p * 2u;
        for (uint32_t u = tid; u < m_valid * 8u; u += 128u) {
            const uint32_t r = u >> 3u, c16 = u & 7u;
            ptx::cp_async_cg_16b(&smA[st][r][c16 ^ (r & 7u)], qr_fp8 + static_cast<size_t>(r) * W_idx.K + kb0 * 32u + c16 * 16u);
        }
        ptx::cp_async_commit();
        for (uint32_t u = tid; u < m_valid * 4u; u += 128u) {
            const uint32_t r = u >> 2u, s = u & 3u;
            smSFA[st][r][s] = __ldg(qr_sc + static_cast<size_t>(r) * KB + kb0 + s);
        }
    };
    issue_smA(0u, 0);
    const uint32_t pairs = P >> 1u;
    const uint32_t ge1 = ((pairs * 1u) >> 2u) << 1u, ge2 = ((pairs * 2u) >> 2u) << 1u, ge3 = ((pairs * 3u) >> 2u) << 1u;
    const uint32_t off1 = 32u * (b1 - b0), off2 = 32u * (b2 - b0), off3 = 32u * (b3 - b0);
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t cur = 0u;
    const uint32_t a_lc = lane >> 4u, ar = (M_TILE == 8) ? (lane & 7u) : (lane & 15u);
    const uint32_t sfa_r = (M_TILE == 8) ? g : ((t & 1u) ? (g + 8u) : g);
    auto run_pair = [&](dev::PanelPairRegs& pr, uint32_t q, int st) {
        if (q == ge1) cur = off1;
        if (q == ge2) cur = off2;
        if (q == ge3) cur = off3;
        Words4 w0, w1;
        pr.template decode<true>(es, cur, true, W_idx.t0, lane, pol, w0, w1);
        if (q + 4u < P) pr.load_fast_weft(rpan, q + 4u, lane, pol);
        const uint32_t sfb4 = __ldg(reinterpret_cast<const uint32_t*>(sb_row + 2u * q));
        const uint32_t sfa4 = *reinterpret_cast<const uint32_t*>(&smSFA[st][sfa_r][0]);
        uint32_t a0, a1, a2, a3;
        ptx::ldmatrix_x4(a0, a1, a2, a3, &smA[st][ar][(0u + a_lc) ^ (ar & 7u)]); if constexpr (M_TILE == 8) { a1 = 0u; a3 = 0u; }
        ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0, a1, a2, a3, w0.x, w0.y, (sfa4 >> 0u) & 255u, (sfb4 >> 0u) & 255u);
        ptx::ldmatrix_x4(a0, a1, a2, a3, &smA[st][ar][(2u + a_lc) ^ (ar & 7u)]); if constexpr (M_TILE == 8) { a1 = 0u; a3 = 0u; }
        ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0, a1, a2, a3, w0.z, w0.w, (sfa4 >> 8u) & 255u, (sfb4 >> 8u) & 255u);
        ptx::ldmatrix_x4(a0, a1, a2, a3, &smA[st][ar][(4u + a_lc) ^ (ar & 7u)]); if constexpr (M_TILE == 8) { a1 = 0u; a3 = 0u; }
        ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0, a1, a2, a3, w1.x, w1.y, (sfa4 >> 16u) & 255u, (sfb4 >> 16u) & 255u);
        ptx::ldmatrix_x4(a0, a1, a2, a3, &smA[st][ar][(6u + a_lc) ^ (ar & 7u)]); if constexpr (M_TILE == 8) { a1 = 0u; a3 = 0u; }
        ptx::mma_m16n8k32_e4m3_e4m3(c[0], c[1], c[2], c[3], a0, a1, a2, a3, w1.z, w1.w, (sfa4 >> 24u) & 255u, (sfb4 >> 24u) & 255u);
    };
    for (uint32_t p = 0u; p < P; p += 4u) {
        if (p + 2u < P) { issue_smA(p + 2u, 1); ptx::cp_async_wait<1>(); } else ptx::cp_async_wait<0>();
        __syncthreads(); run_pair(pr0, p, 0); if (p + 2u < P) __syncthreads();
        if (p + 2u < P) {
            const uint32_t q = p + 2u;
            if (q + 2u < P) { issue_smA(q + 2u, 0); ptx::cp_async_wait<1>(); } else ptx::cp_async_wait<0>();
            __syncthreads(); run_pair(pr1, q, 1); if (q + 2u < P) __syncthreads();
        }
    }
    dev::store_tile16_rope_bf16<(M_TILE == 8)>(
        iq_out, c, 0u, m_valid, n_local + 2u * t, N_IDX, 0u, g, positions, freqs32, 128u);
    if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// ============================================================================
// GPU Round-Trip Decoder & Zero-Scratch On-The-Fly Verifier (4 warps/CTA)
// ============================================================================

template <bool WEFT>
__global__ __launch_bounds__(128)
void z2b_decode_to_raw_gpu_kernel(
    Z2bView W, uint8_t* __restrict__ w_fp8_out, uint8_t* __restrict__ w_scale_out
) {
    __shared__ uint32_t sm_ring[kGroupsPerRowTile][kRingWords];
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;
    const uint32_t r8   = static_cast<uint32_t>(blockIdx.x);
    const uint32_t P    = W.K >> 6u;
    const uint32_t KB   = W.K >> 5u;
    const uint64_t pol  = ptx::evict_first_pol();

    uint32_t p0 = 0u, p1 = 0u;
    group_panels(P, warp, p0, p1);
    if (p0 < p1) {
        const uint32_t grp   = r8 * kGroupsPerRowTile + warp;
        const uint32_t* rpan = W.panels + static_cast<size_t>(r8) * P * kPanelWords;
        dev::RingEscReader es;
        es.begin(sm_ring[warp], W.esc, __ldg(W.boff + grp), __ldg(W.boff + grp + 1u), lane, pol);
        uint32_t cur = 0u;
        uint8_t* row = w_fp8_out + static_cast<size_t>(r8 * 8u + g) * W.K;
        for (uint32_t p = p0; p < p1; p += 2u) {
            dev::PanelPairRegs pr;
            pr.template load<WEFT>(rpan, p, p1, P, lane, pol);
            const bool v1 = (p + 1u < p1);
            Words4 w0, w1;
            pr.decode(es, cur, v1, W.t0, lane, pol, w0, w1);
            *reinterpret_cast<uint32_t*>(row + p * 64u +  0u + 4u * t) = w0.x;
            *reinterpret_cast<uint32_t*>(row + p * 64u + 16u + 4u * t) = w0.y;
            *reinterpret_cast<uint32_t*>(row + p * 64u + 32u + 4u * t) = w0.z;
            *reinterpret_cast<uint32_t*>(row + p * 64u + 48u + 4u * t) = w0.w;
            if (v1) {
                const uint32_t q = p + 1u;
                *reinterpret_cast<uint32_t*>(row + q * 64u +  0u + 4u * t) = w1.x;
                *reinterpret_cast<uint32_t*>(row + q * 64u + 16u + 4u * t) = w1.y;
                *reinterpret_cast<uint32_t*>(row + q * 64u + 32u + 4u * t) = w1.z;
                *reinterpret_cast<uint32_t*>(row + q * 64u + 48u + 4u * t) = w1.w;
            }
        }
    }

    if (W.scale_mode == static_cast<uint32_t>(ScaleMode::Block32x32Raw8)) {
        if ((r8 & 3u) == 0u) {
            const uint32_t rb = r8 >> 2u;
            for (uint32_t kb = threadIdx.x; kb < KB; kb += blockDim.x) {
                w_scale_out[static_cast<size_t>(rb) * KB + kb] = W.scale[static_cast<size_t>(rb) * KB + kb];
            }
        }
    } else if (W.scale_mode == static_cast<uint32_t>(ScaleMode::PerRowBlock32Raw8)) {
        for (uint32_t idx = threadIdx.x; idx < 8u * KB; idx += blockDim.x) {
            const uint32_t row = r8 * 8u + idx / KB;
            const uint32_t kb  = idx % KB;
            w_scale_out[static_cast<size_t>(row) * KB + kb] = W.scale[static_cast<size_t>(row) * KB + kb];
        }
    } else {
        for (uint32_t idx = threadIdx.x; idx < 8u * KB; idx += blockDim.x) {
            const uint32_t row = r8 * 8u + idx / KB;
            const uint32_t kb  = idx % KB;
            const uint32_t d   = W.scale[static_cast<size_t>(row) * P + (kb >> 1u)];
            const uint32_t s   = static_cast<uint32_t>(W.rbase[row]) + ((kb & 1u) ? (d >> 4u) : (d & 15u));
            w_scale_out[static_cast<size_t>(row) * KB + kb] = static_cast<uint8_t>(s);
        }
    }
}

template <bool WEFT>
__global__ __launch_bounds__(128)
void z2b_verify_roundtrip_gpu_kernel(
    Z2bView W,
    const uint8_t* __restrict__ w_fp8_ref,
    const uint8_t* __restrict__ w_scale_ref,
    uint32_t* __restrict__ d_mismatch_count
) {
    __shared__ uint32_t sm_ring[kGroupsPerRowTile][kRingWords];
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;
    const uint32_t r8   = static_cast<uint32_t>(blockIdx.x);
    const uint32_t P    = W.K >> 6u;
    const uint32_t KB   = W.K >> 5u;
    const uint64_t pol  = ptx::evict_first_pol();

    uint32_t local_err = 0u;

    uint32_t p0 = 0u, p1 = 0u;
    group_panels(P, warp, p0, p1);
    if (p0 < p1) {
        const uint32_t grp   = r8 * kGroupsPerRowTile + warp;
        const uint32_t* rpan = W.panels + static_cast<size_t>(r8) * P * kPanelWords;
        dev::RingEscReader es;
        es.begin(sm_ring[warp], W.esc, __ldg(W.boff + grp), __ldg(W.boff + grp + 1u), lane, pol);
        uint32_t cur = 0u;
        const uint8_t* row = w_fp8_ref + static_cast<size_t>(r8 * 8u + g) * W.K;
        for (uint32_t p = p0; p < p1; p += 2u) {
            dev::PanelPairRegs pr;
            pr.template load<WEFT>(rpan, p, p1, P, lane, pol);
            const bool v1 = (p + 1u < p1);
            Words4 w0, w1;
            pr.decode(es, cur, v1, W.t0, lane, pol, w0, w1);
            local_err += (w0.x != *reinterpret_cast<const uint32_t*>(row + p * 64u +  0u + 4u * t)) ? 1u : 0u;
            local_err += (w0.y != *reinterpret_cast<const uint32_t*>(row + p * 64u + 16u + 4u * t)) ? 1u : 0u;
            local_err += (w0.z != *reinterpret_cast<const uint32_t*>(row + p * 64u + 32u + 4u * t)) ? 1u : 0u;
            local_err += (w0.w != *reinterpret_cast<const uint32_t*>(row + p * 64u + 48u + 4u * t)) ? 1u : 0u;
            if (v1) {
                const uint32_t q = p + 1u;
                local_err += (w1.x != *reinterpret_cast<const uint32_t*>(row + q * 64u +  0u + 4u * t)) ? 1u : 0u;
                local_err += (w1.y != *reinterpret_cast<const uint32_t*>(row + q * 64u + 16u + 4u * t)) ? 1u : 0u;
                local_err += (w1.z != *reinterpret_cast<const uint32_t*>(row + q * 64u + 32u + 4u * t)) ? 1u : 0u;
                local_err += (w1.w != *reinterpret_cast<const uint32_t*>(row + q * 64u + 48u + 4u * t)) ? 1u : 0u;
            }
        }
    }

    if (W.scale_mode == static_cast<uint32_t>(ScaleMode::Block32x32Raw8)) {
        if ((r8 & 3u) == 0u) {
            const uint32_t rb = r8 >> 2u;
            for (uint32_t kb = threadIdx.x; kb < KB; kb += blockDim.x) {
                if (W.scale[static_cast<size_t>(rb) * KB + kb] != w_scale_ref[static_cast<size_t>(rb) * KB + kb]) {
                    local_err++;
                }
            }
        }
    } else if (W.scale_mode == static_cast<uint32_t>(ScaleMode::PerRowBlock32Raw8)) {
        for (uint32_t idx = threadIdx.x; idx < 8u * KB; idx += blockDim.x) {
            const uint32_t row = r8 * 8u + idx / KB;
            const uint32_t kb  = idx % KB;
            if (W.scale[static_cast<size_t>(row) * KB + kb] != w_scale_ref[static_cast<size_t>(row) * KB + kb]) {
                local_err++;
            }
        }
    } else {
        for (uint32_t idx = threadIdx.x; idx < 8u * KB; idx += blockDim.x) {
            const uint32_t row = r8 * 8u + idx / KB;
            const uint32_t kb  = idx % KB;
            const uint32_t d   = W.scale[static_cast<size_t>(row) * P + (kb >> 1u)];
            const uint8_t s    = static_cast<uint8_t>(
                static_cast<uint32_t>(W.rbase[row]) + ((kb & 1u) ? (d >> 4u) : (d & 15u)));
            if (s != w_scale_ref[static_cast<size_t>(row) * KB + kb]) {
                local_err++;
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_err += __shfl_down_sync(dev::kFullMask, local_err, off);
    }
    if (lane == 0u && local_err != 0u) {
        atomicAdd(d_mismatch_count, local_err);
    }
}

// ============================================================================
// Device Allocation / Upload & Host Dispatch Wrappers
// ============================================================================

struct Z2bDeviceTensor {
    void*     d_blob = nullptr;
    size_t    bytes  = 0u;
    Z2bHeader hdr{};
    Z2bView   view{};

    bool valid() const noexcept { return d_blob != nullptr && bytes > 0u; }
};

inline void free_z2b_tensor(Z2bDeviceTensor& t) {
    if (t.d_blob) cudaFree(t.d_blob);
    t = Z2bDeviceTensor{};
}

inline cudaError_t upload_z2b_tensor(const Z2bBlob& blob, Z2bDeviceTensor& out) {
    free_z2b_tensor(out);
    if (!blob.compressed || !validate_blob(blob.bytes.data(), blob.bytes.size())) {
        return cudaErrorInvalidValue;
    }
    cudaError_t st = cudaMalloc(&out.d_blob, blob.bytes.size());
    if (st != cudaSuccess) return st;
    st = cudaMemcpy(out.d_blob, blob.bytes.data(), blob.bytes.size(), cudaMemcpyHostToDevice);
    if (st != cudaSuccess) {
        free_z2b_tensor(out);
        return st;
    }
    out.bytes = blob.bytes.size();
    out.hdr   = blob.hdr;
    out.view  = make_view(out.d_blob, out.hdr);
    return cudaSuccess;
}

inline cudaError_t launch_z2b_decode_to_raw_gpu(
    const Z2bView& view, uint8_t* d_w_fp8_out, uint8_t* d_w_scale_out, cudaStream_t stream = nullptr
) {
    if (!view.panels || !view.esc || !view.boff || !view.scale || !d_w_fp8_out || !d_w_scale_out) {
        return cudaErrorInvalidValue;
    }
    if (!shape_ok(view.N, view.K, view.scale_mode)) return cudaErrorInvalidValue;
    const dim3 grid(view.N >> 3u);
    if (view.panel_layout == static_cast<uint32_t>(PanelLayout::WeftPairInterleaved)) {
        z2b_decode_to_raw_gpu_kernel<true><<<grid, 128, 0, stream>>>(view, d_w_fp8_out, d_w_scale_out);
    } else {
        z2b_decode_to_raw_gpu_kernel<false><<<grid, 128, 0, stream>>>(view, d_w_fp8_out, d_w_scale_out);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t verify_z2b_roundtrip_gpu(
    const Z2bView& view,
    const uint8_t* d_w_fp8_ref,
    const uint8_t* d_w_scale_ref,
    cudaStream_t stream,
    uint32_t* h_mismatch_count_out,
    uint32_t* d_mismatch_scratch = nullptr
) {
    if (!view.panels || !view.esc || !view.boff || !view.scale || !d_w_fp8_ref || !d_w_scale_ref ||
        !h_mismatch_count_out) {
        return cudaErrorInvalidValue;
    }
    if (!shape_ok(view.N, view.K, view.scale_mode)) return cudaErrorInvalidValue;

    uint32_t* d_cnt = d_mismatch_scratch;
    bool own_cnt = false;
    if (!d_cnt) {
        cudaError_t st = cudaMalloc(&d_cnt, sizeof(uint32_t));
        if (st != cudaSuccess) return st;
        own_cnt = true;
    }
    cudaError_t st = cudaMemsetAsync(d_cnt, 0, sizeof(uint32_t), stream);
    if (st == cudaSuccess) {
        const dim3 grid(view.N >> 3u);
        if (view.panel_layout == static_cast<uint32_t>(PanelLayout::WeftPairInterleaved)) {
            z2b_verify_roundtrip_gpu_kernel<true><<<grid, 128, 0, stream>>>(
                view, d_w_fp8_ref, d_w_scale_ref, d_cnt);
        } else {
            z2b_verify_roundtrip_gpu_kernel<false><<<grid, 128, 0, stream>>>(
                view, d_w_fp8_ref, d_w_scale_ref, d_cnt);
        }
        st = cudaPeekAtLastError();
    }
    uint32_t h_cnt = 0xFFFFFFFFu;
    if (st == cudaSuccess) {
        st = cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    }
    if (st == cudaSuccess) {
        st = cudaStreamSynchronize(stream);
    }
    if (own_cnt) cudaFree(d_cnt);
    if (st != cudaSuccess) return st;
    *h_mismatch_count_out = h_cnt;
    return cudaSuccess;
}

struct Z2bDecodeLaunchConfig {
    bool     out_bf16     = false;  // false => float32 output, true => bfloat16 output
    bool     enable_pdl   = true;   // PDL is automatically compiled OUT & ignored for M >= 17!
    uint32_t groups       = 1u;     // >1 for grouped LoRA (e.g., wo_a: groups=2, N_per_group=1024)
    uint32_t a_row_stride = 0u;     // 0 => groups * K
    uint32_t a_group_off  = 0u;     // 0 => K
    uint32_t c_row_stride = 0u;     // 0 => W.N
    uint32_t c_group_off  = 0u;     // 0 => W.N / groups
    int      force_mode   = -1;     // -1=auto, 0=seq_rt_small, 1=seq_rt_large, 2=seq_ring, 3=coop4 (M<=16)
    ds41::wormhole::WormholeEpilogueSink wh_sink = {};
    uint32_t* done_arrive_ctr = nullptr;
    uint32_t* done_flag       = nullptr;
};

namespace detail {

template <bool OUT_BF16, int T_M, int FMT, bool USE_PDL = false>
inline cudaError_t dispatch_z2b_wide_t(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const Z2bView& W, void* C_out,
    uint32_t M, uint32_t N_per_group, uint32_t groups,
    uint32_t a_stride, uint32_t a_grp_off,
    uint32_t c_stride, uint32_t c_grp_off,
    bool use_pdl_runtime, int force_mode, cudaStream_t stream,
    const ds41::wormhole::WormholeEpilogueSink& wh_sink,
    uint32_t* done_arrive_ctr = nullptr,
    uint32_t* done_flag = nullptr
) {
    static_assert(!USE_PDL || T_M == 1);
    const uint32_t my      = (M + 16u * static_cast<uint32_t>(T_M) - 1u) / (16u * static_cast<uint32_t>(T_M));
    const uint32_t n_tiles = (N_per_group >> 3u) * groups;
    const bool use_wn1     = (n_tiles <= 96u) && (T_M >= 2);
    const bool use_wn2     = (!use_wn1) && ((n_tiles <= 256u) || (T_M == 4));
    const bool pdl_rt      = USE_PDL && use_pdl_runtime;

    const int32_t* no_pos   = nullptr;
    const float*   no_freqs = nullptr;
    uint8_t*       no_fp8   = nullptr;
    uint8_t*       no_sc    = nullptr;
    if (force_mode != 2 && W.max_rowtile_words <= kBulkRowTileSmallWords) {
        if (use_wn1) {
            static const bool c = []() {
                ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<OUT_BF16, 1, T_M, 0, FMT, USE_PDL>);
                return true;
            }();
            (void)c;
            const dim3 grid(N_per_group >> 3u, my, groups);
            return ptx::launch_pdl_if(
                pdl_rt, grid, dim3(32u), 0u, stream,
                z2b_mxfp8_decode_wide_allwarp_kernel<OUT_BF16, 1, T_M, 0, FMT, USE_PDL>,
                A_fp8, A_scale, W, C_out, M, N_per_group, a_stride, a_grp_off, c_stride, c_grp_off, wh_sink,
                no_pos, no_freqs, 0u, no_fp8, no_sc, done_arrive_ctr, done_flag);
        }
        if (use_wn2) {
            static const bool c = []() {
                ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<OUT_BF16, 2, T_M, 0, FMT, USE_PDL>);
                return true;
            }();
            (void)c;
            const dim3 grid((N_per_group + 15u) / 16u, my, groups);
            return ptx::launch_pdl_if(
                pdl_rt, grid, dim3(64u), 0u, stream,
                z2b_mxfp8_decode_wide_allwarp_kernel<OUT_BF16, 2, T_M, 0, FMT, USE_PDL>,
                A_fp8, A_scale, W, C_out, M, N_per_group, a_stride, a_grp_off, c_stride, c_grp_off, wh_sink,
                no_pos, no_freqs, 0u, no_fp8, no_sc, done_arrive_ctr, done_flag);
        }
        static const bool c = []() {
            ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<OUT_BF16, 4, T_M, 0, FMT, USE_PDL>);
            return true;
        }();
        (void)c;
        const dim3 grid((N_per_group + 31u) / 32u, my, groups);
        return ptx::launch_pdl_if(
            pdl_rt, grid, dim3(128u), 0u, stream,
            z2b_mxfp8_decode_wide_allwarp_kernel<OUT_BF16, 4, T_M, 0, FMT, USE_PDL>,
            A_fp8, A_scale, W, C_out, M, N_per_group, a_stride, a_grp_off, c_stride, c_grp_off, wh_sink,
            no_pos, no_freqs, 0u, no_fp8, no_sc, done_arrive_ctr, done_flag);
    }
    if (force_mode != 2 && W.max_rowtile_words <= kBulkRowTileLargeWords) {
        if (use_wn1) {
            static const bool c = []() {
                ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<OUT_BF16, 1, T_M, 1, FMT, USE_PDL>);
                return true;
            }();
            (void)c;
            const dim3 grid(N_per_group >> 3u, my, groups);
            return ptx::launch_pdl_if(
                pdl_rt, grid, dim3(32u), 0u, stream,
                z2b_mxfp8_decode_wide_allwarp_kernel<OUT_BF16, 1, T_M, 1, FMT, USE_PDL>,
                A_fp8, A_scale, W, C_out, M, N_per_group, a_stride, a_grp_off, c_stride, c_grp_off, wh_sink,
                no_pos, no_freqs, 0u, no_fp8, no_sc, done_arrive_ctr, done_flag);
        }
        if (use_wn2) {
            static const bool c = []() {
                ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<OUT_BF16, 2, T_M, 1, FMT, USE_PDL>);
                return true;
            }();
            (void)c;
            const dim3 grid((N_per_group + 15u) / 16u, my, groups);
            return ptx::launch_pdl_if(
                pdl_rt, grid, dim3(64u), 0u, stream,
                z2b_mxfp8_decode_wide_allwarp_kernel<OUT_BF16, 2, T_M, 1, FMT, USE_PDL>,
                A_fp8, A_scale, W, C_out, M, N_per_group, a_stride, a_grp_off, c_stride, c_grp_off, wh_sink,
                no_pos, no_freqs, 0u, no_fp8, no_sc, done_arrive_ctr, done_flag);
        }
        static const bool c = []() {
            ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<OUT_BF16, 4, T_M, 1, FMT, USE_PDL>);
            return true;
        }();
        (void)c;
        const dim3 grid((N_per_group + 31u) / 32u, my, groups);
        return ptx::launch_pdl_if(
            pdl_rt, grid, dim3(128u), 0u, stream,
            z2b_mxfp8_decode_wide_allwarp_kernel<OUT_BF16, 4, T_M, 1, FMT, USE_PDL>,
            A_fp8, A_scale, W, C_out, M, N_per_group, a_stride, a_grp_off, c_stride, c_grp_off, wh_sink,
            no_pos, no_freqs, 0u, no_fp8, no_sc, done_arrive_ctr, done_flag);
    }
    if (use_wn1) {
        const dim3 grid(N_per_group >> 3u, my, groups);
        return ptx::launch_pdl_if(
            pdl_rt, grid, dim3(32u), 0u, stream,
            z2b_mxfp8_decode_wide_allwarp_kernel<OUT_BF16, 1, T_M, 2, FMT, USE_PDL>,
            A_fp8, A_scale, W, C_out, M, N_per_group, a_stride, a_grp_off, c_stride, c_grp_off, wh_sink,
            no_pos, no_freqs, 0u, no_fp8, no_sc, done_arrive_ctr, done_flag);
    }
    if (use_wn2) {
        const dim3 grid((N_per_group + 15u) / 16u, my, groups);
        return ptx::launch_pdl_if(
            pdl_rt, grid, dim3(64u), 0u, stream,
            z2b_mxfp8_decode_wide_allwarp_kernel<OUT_BF16, 2, T_M, 2, FMT, USE_PDL>,
            A_fp8, A_scale, W, C_out, M, N_per_group, a_stride, a_grp_off, c_stride, c_grp_off, wh_sink,
            no_pos, no_freqs, 0u, no_fp8, no_sc, done_arrive_ctr, done_flag);
    }
    const dim3 grid((N_per_group + 31u) / 32u, my, groups);
    return ptx::launch_pdl_if(
        pdl_rt, grid, dim3(128u), 0u, stream,
        z2b_mxfp8_decode_wide_allwarp_kernel<OUT_BF16, 4, T_M, 2, FMT, USE_PDL>,
        A_fp8, A_scale, W, C_out, M, N_per_group, a_stride, a_grp_off, c_stride, c_grp_off, wh_sink,
        no_pos, no_freqs, 0u, no_fp8, no_sc, done_arrive_ctr, done_flag);
}

template <bool OUT_BF16, bool M_LE_8, bool USE_PDL, int FMT>
inline cudaError_t dispatch_z2b_small_m(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const Z2bView& W, void* C_out,
    uint32_t M, uint32_t N_per_group, uint32_t groups,
    uint32_t a_stride, uint32_t a_grp_off,
    uint32_t c_stride, uint32_t c_grp_off,
    bool use_pdl_runtime, int force_mode, cudaStream_t stream,
    const ds41::wormhole::WormholeEpilogueSink& wh_sink
) {
    const uint32_t P       = W.K >> 6u;
    const uint32_t max_gp  = max_group_panels(P);
    const uint32_t n_tiles = (N_per_group >> 3u) * groups;

    const bool can_coop4    = (W.max_group_words <= kBulkGroupMaxWords) && (max_gp > 0u) && (max_gp <= kCoop4MaxGroupPanels);
    const bool can_rt_small = (W.max_rowtile_words <= kBulkRowTileSmallWords);
    const bool can_rt_large = (W.max_rowtile_words <= kBulkRowTileLargeWords);

    // For M = 9..16 with medium/large N: shared-smA all-warp T_M=1 avoids 16x A __ldg/warp
    // while retaining full PDL overlap!
    if constexpr (!M_LE_8) {
        if (force_mode < 0 && !(can_coop4 && n_tiles <= 144u && P >= 16u)) {
            return dispatch_z2b_wide_t<OUT_BF16, 1, FMT, USE_PDL>(
                A_fp8, A_scale, W, C_out, M, N_per_group, groups,
                a_stride, a_grp_off, c_stride, c_grp_off, use_pdl_runtime, force_mode, stream, wh_sink);
        }
    }

    int mode = force_mode;
    if (mode < 0) {
        if (can_coop4 && n_tiles <= 144u && P >= 16u) {
            mode = 3;
        } else if (can_rt_small) {
            mode = 0;
        } else if (can_rt_large) {
            mode = 1;
        } else {
            mode = 2;
        }
    }

    if (mode == 3 && can_coop4) {
        static const bool carved = []() {
            ptx::prefer_max_shared(z2b_mxfp8_decode_coop4_kernel<OUT_BF16, M_LE_8, USE_PDL, FMT>);
            return true;
        }();
        (void)carved;
        const size_t smem_bytes = static_cast<size_t>(3u) * max_gp * 32u * sizeof(uint4);
        const dim3 grid(N_per_group >> 3u, 1u, groups);
        return ptx::launch_pdl_if(
            USE_PDL && use_pdl_runtime, grid, dim3(128u), smem_bytes, stream,
            z2b_mxfp8_decode_coop4_kernel<OUT_BF16, M_LE_8, USE_PDL, FMT>,
            A_fp8, A_scale, W, C_out, M, N_per_group,
            a_stride, a_grp_off, c_stride, c_grp_off, max_gp, wh_sink);
    }

    const int32_t* no_pos   = nullptr;
    const float*   no_freqs = nullptr;
    if (mode == 0 && can_rt_small) {
        static const bool c0 = []() {
            ptx::prefer_max_shared(z2b_mxfp8_decode_seq16_kernel<OUT_BF16, 1, M_LE_8, USE_PDL, 0, FMT>);
            return true;
        }();
        (void)c0;
        const dim3 grid(N_per_group >> 3u, 1u, groups);
        return ptx::launch_pdl_if(
            USE_PDL && use_pdl_runtime, grid, dim3(32u), 0u, stream,
            z2b_mxfp8_decode_seq16_kernel<OUT_BF16, 1, M_LE_8, USE_PDL, 0, FMT>,
            A_fp8, A_scale, W, C_out, M, N_per_group, a_stride, a_grp_off, c_stride, c_grp_off, wh_sink,
            no_pos, no_freqs, 0u);
    }

    if (mode == 1 && can_rt_large) {
        static const bool c1 = []() {
            ptx::prefer_max_shared(z2b_mxfp8_decode_seq16_kernel<OUT_BF16, 1, M_LE_8, USE_PDL, 1, FMT>);
            return true;
        }();
        (void)c1;
        const dim3 grid(N_per_group >> 3u, 1u, groups);
        return ptx::launch_pdl_if(
            USE_PDL && use_pdl_runtime, grid, dim3(32u), 0u, stream,
            z2b_mxfp8_decode_seq16_kernel<OUT_BF16, 1, M_LE_8, USE_PDL, 1, FMT>,
            A_fp8, A_scale, W, C_out, M, N_per_group, a_stride, a_grp_off, c_stride, c_grp_off, wh_sink,
            no_pos, no_freqs, 0u);
    }

    const dim3 grid(N_per_group >> 3u, 1u, groups);
    return ptx::launch_pdl_if(
        USE_PDL && use_pdl_runtime, grid, dim3(32u), 0u, stream,
        z2b_mxfp8_decode_seq16_kernel<OUT_BF16, 1, M_LE_8, USE_PDL, 2, FMT>,
        A_fp8, A_scale, W, C_out, M, N_per_group, a_stride, a_grp_off, c_stride, c_grp_off, wh_sink,
        no_pos, no_freqs, 0u);
}

template <bool OUT_BF16, int FMT>
inline cudaError_t dispatch_z2b_m(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const Z2bView& W, void* C_out,
    uint32_t M, uint32_t N_per_group, uint32_t groups,
    uint32_t a_stride, uint32_t a_grp_off,
    uint32_t c_stride, uint32_t c_grp_off,
    bool enable_pdl, int force_mode, cudaStream_t stream,
    const ds41::wormhole::WormholeEpilogueSink& wh_sink,
    uint32_t* done_arrive_ctr = nullptr,
    uint32_t* done_flag = nullptr
) {
    if (M <= 8u) {
        if (done_flag != nullptr) return cudaErrorNotSupported;
        if (enable_pdl) {
            return dispatch_z2b_small_m<OUT_BF16, true, true, FMT>(
                A_fp8, A_scale, W, C_out, M, N_per_group, groups,
                a_stride, a_grp_off, c_stride, c_grp_off, true, force_mode, stream, wh_sink);
        }
        return dispatch_z2b_small_m<OUT_BF16, true, false, FMT>(
            A_fp8, A_scale, W, C_out, M, N_per_group, groups,
            a_stride, a_grp_off, c_stride, c_grp_off, false, force_mode, stream, wh_sink);
    }
    if (M <= 16u) {
        if (done_flag != nullptr) return cudaErrorNotSupported;
        if (enable_pdl) {
            return dispatch_z2b_small_m<OUT_BF16, false, true, FMT>(
                A_fp8, A_scale, W, C_out, M, N_per_group, groups,
                a_stride, a_grp_off, c_stride, c_grp_off, true, force_mode, stream, wh_sink);
        }
        return dispatch_z2b_small_m<OUT_BF16, false, false, FMT>(
            A_fp8, A_scale, W, C_out, M, N_per_group, groups,
            a_stride, a_grp_off, c_stride, c_grp_off, false, force_mode, stream, wh_sink);
    }
    // M >= 17: PDL strictly compiled OUT (USE_PDL = false)!
    if (M <= 32u) {
        return dispatch_z2b_wide_t<OUT_BF16, 2, FMT, false>(
            A_fp8, A_scale, W, C_out, M, N_per_group, groups,
            a_stride, a_grp_off, c_stride, c_grp_off, false, force_mode, stream, wh_sink,
            done_arrive_ctr, done_flag);
    }
    if (M <= 48u) {
        return dispatch_z2b_wide_t<OUT_BF16, 3, FMT, false>(
            A_fp8, A_scale, W, C_out, M, N_per_group, groups,
            a_stride, a_grp_off, c_stride, c_grp_off, false, force_mode, stream, wh_sink,
            done_arrive_ctr, done_flag);
    }
    return dispatch_z2b_wide_t<OUT_BF16, 4, FMT, false>(
        A_fp8, A_scale, W, C_out, M, N_per_group, groups,
        a_stride, a_grp_off, c_stride, c_grp_off, false, force_mode, stream, wh_sink,
        done_arrive_ctr, done_flag);
}

}  // namespace detail

inline cudaError_t launch_linear_z2b_mxfp8_decode(
    const uint8_t* A_fp8,
    const uint8_t* A_scale,
    const Z2bView& W,
    void* C_out,
    uint32_t M,
    const Z2bDecodeLaunchConfig& cfg,
    cudaStream_t stream = nullptr
) {
    if (!A_fp8 || !A_scale || !C_out || M == 0u || cfg.groups == 0u) return cudaErrorInvalidValue;
    if (!W.panels || !W.esc || !W.boff || !W.scale) return cudaErrorInvalidValue;
    if (!shape_ok(W.N, W.K, W.scale_mode) || !panel_layout_ok(W.panel_layout)) return cudaErrorInvalidValue;
    if ((W.N % cfg.groups) != 0u) return cudaErrorInvalidValue;
    const uint32_t N_per_group = W.N / cfg.groups;
    if ((N_per_group & 7u) != 0u) return cudaErrorInvalidValue;
    if (W.scale_mode == static_cast<uint32_t>(ScaleMode::Block32x32Raw8) && (N_per_group & 31u) != 0u) {
        return cudaErrorInvalidValue;
    }

    const uint32_t a_stride  = cfg.a_row_stride ? cfg.a_row_stride : (cfg.groups * W.K);
    const uint32_t a_grp_off = cfg.a_group_off  ? cfg.a_group_off  : W.K;
    const uint32_t c_stride  = cfg.c_row_stride ? cfg.c_row_stride : W.N;
    const uint32_t c_grp_off = cfg.c_group_off  ? cfg.c_group_off  : N_per_group;
    if ((a_stride & 31u) != 0u || (a_grp_off & 31u) != 0u) return cudaErrorInvalidValue;

    const bool weft = (W.panel_layout == static_cast<uint32_t>(PanelLayout::WeftPairInterleaved));
    const bool fast_b32 =
        weft &&
        (W.scale_mode == static_cast<uint32_t>(ScaleMode::Block32x32Raw8)) &&
        (((W.K >> 6u) & 1u) == 0u) &&
        ((a_stride & 127u) == 0u) &&
        ((a_grp_off & 127u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(A_scale) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(W.scale) & 3u) == 0u);

    if (cfg.out_bf16) {
        if (fast_b32) {
            return detail::dispatch_z2b_m<true, 2>(
                A_fp8, A_scale, W, C_out, M, N_per_group, cfg.groups,
                a_stride, a_grp_off, c_stride, c_grp_off, cfg.enable_pdl, cfg.force_mode, stream, cfg.wh_sink,
                cfg.done_arrive_ctr, cfg.done_flag);
        }
        if (weft) {
            return detail::dispatch_z2b_m<true, 1>(
                A_fp8, A_scale, W, C_out, M, N_per_group, cfg.groups,
                a_stride, a_grp_off, c_stride, c_grp_off, cfg.enable_pdl, cfg.force_mode, stream, cfg.wh_sink,
                cfg.done_arrive_ctr, cfg.done_flag);
        }
        return detail::dispatch_z2b_m<true, 0>(
            A_fp8, A_scale, W, C_out, M, N_per_group, cfg.groups,
            a_stride, a_grp_off, c_stride, c_grp_off, cfg.enable_pdl, cfg.force_mode, stream, cfg.wh_sink,
            cfg.done_arrive_ctr, cfg.done_flag);
    }
    if (fast_b32) {
        return detail::dispatch_z2b_m<false, 2>(
            A_fp8, A_scale, W, C_out, M, N_per_group, cfg.groups,
            a_stride, a_grp_off, c_stride, c_grp_off, cfg.enable_pdl, cfg.force_mode, stream, cfg.wh_sink,
            cfg.done_arrive_ctr, cfg.done_flag);
    }
    if (weft) {
        return detail::dispatch_z2b_m<false, 1>(
            A_fp8, A_scale, W, C_out, M, N_per_group, cfg.groups,
            a_stride, a_grp_off, c_stride, c_grp_off, cfg.enable_pdl, cfg.force_mode, stream, cfg.wh_sink,
            cfg.done_arrive_ctr, cfg.done_flag);
    }
    return detail::dispatch_z2b_m<false, 0>(
        A_fp8, A_scale, W, C_out, M, N_per_group, cfg.groups,
        a_stride, a_grp_off, c_stride, c_grp_off, cfg.enable_pdl, cfg.force_mode, stream, cfg.wh_sink,
        cfg.done_arrive_ctr, cfg.done_flag);
}

// ============================================================================
// Pass 15S Public Launchers: Fused Z2B+RoPE (wq_b, idx_wq_b), Z2B+FP8 (wo_a),
//   ODD_P Z2B+devflag/wh (shared_w2), & RIDES Co-Scheduled idx_wq_b + idx_iw!
// ============================================================================

template <int HEAD_DIM>
inline cudaError_t launch_z2b_rope_bf16_decode(
    const uint8_t* A_fp8,
    const uint8_t* A_scale,
    const Z2bView& W,
    __nv_bfloat16* C_out,
    uint32_t M,
    const int32_t* positions,
    const float* freqs32,
    bool enable_pdl,
    bool tide_m8,
    cudaStream_t stream = nullptr
) {
    if (!A_fp8 || !A_scale || !C_out || !positions || !freqs32 || M == 0u || M > 48u) return cudaErrorInvalidValue;
    if (!W.panels || !W.esc || !W.boff || !W.scale) return cudaErrorInvalidValue;
    if (W.panel_layout != static_cast<uint32_t>(PanelLayout::WeftPairInterleaved) ||
        W.scale_mode != static_cast<uint32_t>(ScaleMode::Block32x32Raw8)) return cudaErrorInvalidValue;
    if ((W.N & 31u) != 0u || (W.K & 127u) != 0u) return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(A_scale) | reinterpret_cast<uintptr_t>(W.scale)) & 3u) != 0u) return cudaErrorInvalidValue;

    const dim3 grid(W.N >> 5u, 1u, 1u);
    if (M <= 16u) {
        const bool use_m8  = tide_m8 && (M <= 8u);
        const bool use_pdl = enable_pdl;
        auto dispatch_cap = [&](auto m_tag, auto pdl_tag) -> cudaError_t {
            constexpr int MT   = decltype(m_tag)::value;
            constexpr bool PDL = decltype(pdl_tag)::value;
            if (W.max_rowtile_words <= 256u) {
                return ptx::launch_pdl_if(
                    PDL, grid, dim3(128u), 0u, stream,
                    z2b_mxfp8_decode_tide_sma_kernel<true, 4, MT, 256u, (MT == 8 ? 6 : 4), false, 1, HEAD_DIM, PDL>,
                    A_fp8, A_scale, W, static_cast<void*>(C_out), M, W.N, W.K, 0u, W.N, 0u,
                    positions, freqs32, static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                    ds41::wormhole::WormholeEpilogueSink{});
            }
            if (W.max_rowtile_words <= 448u) {
                return ptx::launch_pdl_if(
                    PDL, grid, dim3(128u), 0u, stream,
                    z2b_mxfp8_decode_tide_sma_kernel<true, 4, MT, 448u, 4, false, 1, HEAD_DIM, PDL>,
                    A_fp8, A_scale, W, static_cast<void*>(C_out), M, W.N, W.K, 0u, W.N, 0u,
                    positions, freqs32, static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                    ds41::wormhole::WormholeEpilogueSink{});
            }
            if (W.max_rowtile_words <= 640u) {
                return ptx::launch_pdl_if(
                    PDL, grid, dim3(128u), 0u, stream,
                    z2b_mxfp8_decode_tide_sma_kernel<true, 4, MT, 640u, 4, false, 1, HEAD_DIM, PDL>,
                    A_fp8, A_scale, W, static_cast<void*>(C_out), M, W.N, W.K, 0u, W.N, 0u,
                    positions, freqs32, static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                    ds41::wormhole::WormholeEpilogueSink{});
            }
            return cudaErrorNotSupported;
        };
        if (use_m8) {
            return use_pdl ? dispatch_cap(std::integral_constant<int, 8>{}, std::true_type{})
                           : dispatch_cap(std::integral_constant<int, 8>{}, std::false_type{});
        }
        return use_pdl ? dispatch_cap(std::integral_constant<int, 16>{}, std::true_type{})
                       : dispatch_cap(std::integral_constant<int, 16>{}, std::false_type{});
    }

    // M = 17..48: wide_allwarp (T_M = 2 or 3, PDL compiled OUT) with fused Tail-64 RoPE!
    const int esc_m = (W.max_rowtile_words <= kBulkRowTileSmallWords)
                          ? 0
                          : ((W.max_rowtile_words <= kBulkRowTileLargeWords) ? 1 : 2);
    if (M <= 32u) {
        if (esc_m == 0) {
            z2b_mxfp8_decode_wide_allwarp_kernel<true, 4, 2, 0, 2, false><<<grid, 128u, 0u, stream>>>(
                A_fp8, A_scale, W, static_cast<void*>(C_out), M, W.N, W.K, 0u, W.N, 0u,
                ds41::wormhole::WormholeEpilogueSink{}, positions, freqs32, static_cast<uint32_t>(HEAD_DIM));
        } else if (esc_m == 1) {
            z2b_mxfp8_decode_wide_allwarp_kernel<true, 4, 2, 1, 2, false><<<grid, 128u, 0u, stream>>>(
                A_fp8, A_scale, W, static_cast<void*>(C_out), M, W.N, W.K, 0u, W.N, 0u,
                ds41::wormhole::WormholeEpilogueSink{}, positions, freqs32, static_cast<uint32_t>(HEAD_DIM));
        } else {
            z2b_mxfp8_decode_wide_allwarp_kernel<true, 4, 2, 2, 2, false><<<grid, 128u, 0u, stream>>>(
                A_fp8, A_scale, W, static_cast<void*>(C_out), M, W.N, W.K, 0u, W.N, 0u,
                ds41::wormhole::WormholeEpilogueSink{}, positions, freqs32, static_cast<uint32_t>(HEAD_DIM));
        }
        return cudaPeekAtLastError();
    }
    if (esc_m == 0) {
        z2b_mxfp8_decode_wide_allwarp_kernel<true, 4, 3, 0, 2, false><<<grid, 128u, 0u, stream>>>(
            A_fp8, A_scale, W, static_cast<void*>(C_out), M, W.N, W.K, 0u, W.N, 0u,
            ds41::wormhole::WormholeEpilogueSink{}, positions, freqs32, static_cast<uint32_t>(HEAD_DIM));
    } else if (esc_m == 1) {
        z2b_mxfp8_decode_wide_allwarp_kernel<true, 4, 3, 1, 2, false><<<grid, 128u, 0u, stream>>>(
            A_fp8, A_scale, W, static_cast<void*>(C_out), M, W.N, W.K, 0u, W.N, 0u,
            ds41::wormhole::WormholeEpilogueSink{}, positions, freqs32, static_cast<uint32_t>(HEAD_DIM));
    } else {
        z2b_mxfp8_decode_wide_allwarp_kernel<true, 4, 3, 2, 2, false><<<grid, 128u, 0u, stream>>>(
            A_fp8, A_scale, W, static_cast<void*>(C_out), M, W.N, W.K, 0u, W.N, 0u,
            ds41::wormhole::WormholeEpilogueSink{}, positions, freqs32, static_cast<uint32_t>(HEAD_DIM));
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_z2b_wo_a_fp8_decode(
    const uint8_t* A_fp8,
    const uint8_t* A_scale,
    const Z2bView& W,
    __nv_bfloat16* scratch_bf16,
    uint32_t* blk_arrive_ctr,
    uint8_t* C_fp8_out,
    uint8_t* C_sc_out,
    uint32_t M, uint32_t N_per_group, uint32_t groups,
    bool enable_pdl,
    cudaStream_t stream = nullptr
) {
    if (!A_fp8 || !A_scale || !scratch_bf16 || !blk_arrive_ctr || !C_fp8_out || !C_sc_out) return cudaErrorInvalidValue;
    if (M == 0u || M > 48u || groups == 0u || (N_per_group & 31u) != 0u || (W.K & 127u) != 0u) return cudaErrorInvalidValue;
    if (W.N != N_per_group * groups) return cudaErrorInvalidValue;
    if (W.panel_layout != static_cast<uint32_t>(PanelLayout::WeftPairInterleaved) ||
        W.scale_mode != static_cast<uint32_t>(ScaleMode::Block32x32Raw8)) return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(A_scale) | reinterpret_cast<uintptr_t>(W.scale)) & 3u) != 0u) return cudaErrorInvalidValue;

    const dim3 grid(N_per_group >> 3u, 1u, groups);
    const uint32_t a_stride = groups * W.K;
    const uint32_t c_stride = W.N;

    if (M <= 16u) {
        auto dispatch = [&](auto m_tag, auto pdl_tag) -> cudaError_t {
            constexpr int MT   = decltype(m_tag)::value;
            constexpr bool PDL = decltype(pdl_tag)::value;
            if (W.max_rowtile_words <= 640u) {
                return ptx::launch_pdl_if(
                    PDL, grid, dim3(32u), 0u, stream,
                    z2b_mxfp8_decode_woa_atomic_quant_kernel<MT, 640u, 16, PDL>,
                    A_fp8, A_scale, W, scratch_bf16, blk_arrive_ctr, C_fp8_out, C_sc_out,
                    M, N_per_group, a_stride, W.K, c_stride, N_per_group);
            }
            if (W.max_rowtile_words <= 1280u) {
                return ptx::launch_pdl_if(
                    PDL, grid, dim3(32u), 0u, stream,
                    z2b_mxfp8_decode_woa_atomic_quant_kernel<MT, 1280u, 12, PDL>,
                    A_fp8, A_scale, W, scratch_bf16, blk_arrive_ctr, C_fp8_out, C_sc_out,
                    M, N_per_group, a_stride, W.K, c_stride, N_per_group);
            }
            if (W.max_rowtile_words <= 1600u) {
                return ptx::launch_pdl_if(
                    PDL, grid, dim3(32u), 0u, stream,
                    z2b_mxfp8_decode_woa_atomic_quant_kernel<MT, 1600u, 8, PDL>,
                    A_fp8, A_scale, W, scratch_bf16, blk_arrive_ctr, C_fp8_out, C_sc_out,
                    M, N_per_group, a_stride, W.K, c_stride, N_per_group);
            }
            return cudaErrorNotSupported;
        };

        if (M <= 8u) {
            return enable_pdl ? dispatch(std::integral_constant<int, 8>{}, std::true_type{})
                              : dispatch(std::integral_constant<int, 8>{}, std::false_type{});
        }
        return enable_pdl ? dispatch(std::integral_constant<int, 16>{}, std::true_type{})
                          : dispatch(std::integral_constant<int, 16>{}, std::false_type{});
    }

    // M = 17..48: Shared-smA 4-warp Z2B wo_a + zero-atomic in-CTA Block-32 FP8 quant (T_M = 2 or 3, PDL OUT!)
    const dim3 wgrid(N_per_group >> 5u, 1u, groups);
    const int esc_m = (W.max_rowtile_words <= kBulkRowTileSmallWords)
                          ? 0
                          : ((W.max_rowtile_words <= kBulkRowTileLargeWords) ? 1 : 2);
    auto dispatch_wide = [&](auto tm_tag) -> cudaError_t {
        constexpr int TM = decltype(tm_tag)::value;
        if (esc_m == 0) {
            z2b_mxfp8_decode_wide_allwarp_kernel<true, 4, TM, 0, 2, false><<<wgrid, 128u, 0u, stream>>>(
                A_fp8, A_scale, W, nullptr, M, N_per_group, a_stride, W.K, c_stride, N_per_group,
                ds41::wormhole::WormholeEpilogueSink{}, nullptr, nullptr, 0u, C_fp8_out, C_sc_out);
        } else if (esc_m == 1) {
            z2b_mxfp8_decode_wide_allwarp_kernel<true, 4, TM, 1, 2, false><<<wgrid, 128u, 0u, stream>>>(
                A_fp8, A_scale, W, nullptr, M, N_per_group, a_stride, W.K, c_stride, N_per_group,
                ds41::wormhole::WormholeEpilogueSink{}, nullptr, nullptr, 0u, C_fp8_out, C_sc_out);
        } else {
            z2b_mxfp8_decode_wide_allwarp_kernel<true, 4, TM, 2, 2, false><<<wgrid, 128u, 0u, stream>>>(
                A_fp8, A_scale, W, nullptr, M, N_per_group, a_stride, W.K, c_stride, N_per_group,
                ds41::wormhole::WormholeEpilogueSink{}, nullptr, nullptr, 0u, C_fp8_out, C_sc_out);
        }
        return cudaPeekAtLastError();
    };
    if (M <= 32u) return dispatch_wide(std::integral_constant<int, 2>{});
    return dispatch_wide(std::integral_constant<int, 3>{});
}

inline cudaError_t launch_z2b_shared_w2_decode(
    const uint8_t* A_fp8,
    const uint8_t* A_scale,
    const Z2bView& W,
    float* C_out,
    uint32_t M,
    bool enable_pdl,
    bool tide_m8,
    uint32_t* done_arrive_ctr = nullptr,
    uint32_t* done_flag = nullptr,
    ds41::wormhole::WormholeEpilogueSink wh_sink = {},
    cudaStream_t stream = nullptr
) {
    if (!A_fp8 || !A_scale || !C_out || M == 0u || M > 48u) return cudaErrorInvalidValue;
    if (!W.panels || !W.esc || !W.boff || !W.scale) return cudaErrorInvalidValue;
    if (W.panel_layout != static_cast<uint32_t>(PanelLayout::WeftPairInterleaved) ||
        W.scale_mode != static_cast<uint32_t>(ScaleMode::Block32x32Raw8)) return cudaErrorInvalidValue;
    if ((W.N & 31u) != 0u || (W.K & 63u) != 0u) return cudaErrorInvalidValue;

    if (M <= 16u) {
        const dim3 grid(W.N >> 5u, 1u, 1u);
        const bool is_odd_p = (((W.K >> 6u) & 1u) != 0u);
        const bool use_m8   = tide_m8 && (M <= 8u);
        auto dispatch = [&](auto m_tag, auto odd_tag, auto pdl_tag) -> cudaError_t {
            constexpr int MT   = decltype(m_tag)::value;
            constexpr bool ODD = decltype(odd_tag)::value;
            constexpr bool PDL = decltype(pdl_tag)::value;
            if (W.max_rowtile_words <= 224u) {
                return ptx::launch_pdl_if(
                    PDL, grid, dim3(128u), 0u, stream,
                    z2b_mxfp8_decode_tide_sma_kernel<false, 4, MT, 224u, (MT == 8 ? 6 : 4), ODD, 0, 512, PDL>,
                    A_fp8, A_scale, W, static_cast<void*>(C_out), M, W.N, W.K, 0u, W.N, 0u,
                    static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr),
                    done_arrive_ctr, done_flag, wh_sink);
            }
            if (W.max_rowtile_words <= 320u) {
                return ptx::launch_pdl_if(
                    PDL, grid, dim3(128u), 0u, stream,
                    z2b_mxfp8_decode_tide_sma_kernel<false, 4, MT, 320u, 4, ODD, 0, 512, PDL>,
                    A_fp8, A_scale, W, static_cast<void*>(C_out), M, W.N, W.K, 0u, W.N, 0u,
                    static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr),
                    done_arrive_ctr, done_flag, wh_sink);
            }
            return cudaErrorNotSupported;
        };
        if (is_odd_p) {
            if (use_m8) {
                return enable_pdl ? dispatch(std::integral_constant<int, 8>{}, std::true_type{}, std::true_type{})
                                  : dispatch(std::integral_constant<int, 8>{}, std::true_type{}, std::false_type{});
            }
            return enable_pdl ? dispatch(std::integral_constant<int, 16>{}, std::true_type{}, std::true_type{})
                              : dispatch(std::integral_constant<int, 16>{}, std::true_type{}, std::false_type{});
        }
        if (use_m8) {
            return enable_pdl ? dispatch(std::integral_constant<int, 8>{}, std::false_type{}, std::true_type{})
                              : dispatch(std::integral_constant<int, 8>{}, std::false_type{}, std::false_type{});
        }
        return enable_pdl ? dispatch(std::integral_constant<int, 16>{}, std::false_type{}, std::true_type{})
                          : dispatch(std::integral_constant<int, 16>{}, std::false_type{}, std::false_type{});
    }

    // Pass 25A: M = 17..48 wide_allwarp path now supports full dev-flag signaling!
    if ((done_flag != nullptr) != (done_arrive_ctr != nullptr)) return cudaErrorInvalidValue;
    Z2bDecodeLaunchConfig cfg{};
    cfg.out_bf16        = false;
    cfg.enable_pdl      = false;
    cfg.groups          = 1u;
    cfg.wh_sink         = wh_sink;
    cfg.done_arrive_ctr = done_arrive_ctr;
    cfg.done_flag       = done_flag;
    return launch_linear_z2b_mxfp8_decode(A_fp8, A_scale, W, C_out, M, cfg, stream);
}

inline cudaError_t launch_z2b_rides_idx_wqb_plus_iw(
    const uint8_t* qr_fp8, const uint8_t* qr_sc,
    const Z2bView& W_idx, __nv_bfloat16* iq_out,
    const int32_t* positions, const float* freqs32,
    const __nv_bfloat16* X_in, const __nv_bfloat16* W_iw,
    float* iw_out, float iw_scale,
    uint32_t M, bool enable_pdl,
    cudaStream_t stream = nullptr
) {
    if (!qr_fp8 || !qr_sc || !iq_out || !positions || !freqs32 || !X_in || !W_iw || !iw_out) return cudaErrorInvalidValue;
    if (M == 0u || M > 16u || W_idx.N != 4096u || (W_idx.K & 127u) != 0u) return cudaErrorInvalidValue;
    if (W_idx.panel_layout != static_cast<uint32_t>(PanelLayout::WeftPairInterleaved) ||
        W_idx.scale_mode != static_cast<uint32_t>(ScaleMode::Block32x32Raw8)) return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(qr_sc) | reinterpret_cast<uintptr_t>(W_idx.scale)) & 3u) != 0u) return cudaErrorInvalidValue;
    if (((reinterpret_cast<uintptr_t>(X_in) | reinterpret_cast<uintptr_t>(W_iw)) & 15u) != 0u) return cudaErrorInvalidValue;

    const dim3 grid(128u + 32u, 1u, 1u);
    auto dispatch = [&](auto m_tag, auto pdl_tag) -> cudaError_t {
        constexpr int MT   = decltype(m_tag)::value;
        constexpr bool PDL = decltype(pdl_tag)::value;
        if (W_idx.max_rowtile_words <= 256u) {
            return ptx::launch_pdl_if(
                PDL, grid, dim3(128u), 0u, stream,
                z2b_rides_idx_wqb_plus_iw_kernel<MT, 256u, (MT == 8 ? 6 : 4), PDL>,
                qr_fp8, qr_sc, W_idx, iq_out, positions, freqs32, X_in, W_iw, iw_out, iw_scale, M);
        }
        if (W_idx.max_rowtile_words <= 448u) {
            return ptx::launch_pdl_if(
                PDL, grid, dim3(128u), 0u, stream,
                z2b_rides_idx_wqb_plus_iw_kernel<MT, 448u, 4, PDL>,
                qr_fp8, qr_sc, W_idx, iq_out, positions, freqs32, X_in, W_iw, iw_out, iw_scale, M);
        }
        if (W_idx.max_rowtile_words <= 640u) {
            return ptx::launch_pdl_if(
                PDL, grid, dim3(128u), 0u, stream,
                z2b_rides_idx_wqb_plus_iw_kernel<MT, 640u, 4, PDL>,
                qr_fp8, qr_sc, W_idx, iq_out, positions, freqs32, X_in, W_iw, iw_out, iw_scale, M);
        }
        return cudaErrorNotSupported;
    };
    if (M <= 8u) {
        return enable_pdl ? dispatch(std::integral_constant<int, 8>{}, std::true_type{})
                          : dispatch(std::integral_constant<int, 8>{}, std::false_type{});
    }
    return enable_pdl ? dispatch(std::integral_constant<int, 16>{}, std::true_type{})
                      : dispatch(std::integral_constant<int, 16>{}, std::false_type{});
}

}  // namespace ds41::z2b
