#pragma once

// Pass 37D companion to the existing v1 codec. No format or bridge changes.
#include "ds41_z2b_mxfp8.hpp"
#include <type_traits>
#ifdef __CUDACC__
#include "ds41_z2b_mxfp8_cuda.cuh"
#include "ds41_decode_fused.cuh"
#endif

namespace ds41::p37d {

inline bool weft_b32(const z2b::Z2bView& w) {
    return w.panel_layout == uint32_t(z2b::PanelLayout::WeftPairInterleaved) &&
           w.scale_mode == uint32_t(z2b::ScaleMode::Block32x32Raw8) &&
           z2b::shape_ok(w.N, w.K, w.scale_mode);
}

// Nine K64 panels in shared W2 give an 18-byte scale stride. The odd-panel
// MmaCtxSmall path can load two uint16_t halves and a final uint16_t tail.
inline bool aligned_activation_scales(const uint8_t* sa, unsigned k) {
    return sa && !(uintptr_t(sa) & (k == 576 ? 1u : 3u));
}

// K=5120 has 4 groups of 20 panels. Index the middle of each group
// (in bits relative to its word-aligned start). 8 extra bytes per 40 KiB.
// Build once from the same validated host blob used for device upload.
inline bool make_midpoints(const z2b::Z2bBlob& blob, std::vector<uint16_t>& mid) {
    mid.clear();
    if (!blob.compressed || !z2b::validate_blob(blob.bytes.data(), blob.bytes.size()) ||
        std::memcmp(&blob.hdr, blob.bytes.data(), sizeof(blob.hdr)) != 0) return false;
    const auto w = z2b::make_view(blob.bytes.data(), blob.hdr);
    if (!weft_b32(w) || w.K != 5120) return false;
    mid.resize(w.N/2);
    for (size_t g = 0; g < mid.size(); ++g) {
        const uint32_t* p = w.panels + g*10*z2b::kPairWords + z2b::kPairPlane1WordOff;
        unsigned count = 0;
        for (int pair = 0; pair < 5; ++pair)
            for (int i = 0; i < 64; ++i)
                count += z2b::esc_count(p[pair*z2b::kPairWords+i]);
        mid[g] = uint16_t(4*count);
    }
    return true;
}

#ifdef __CUDACC__
// P12-compatible scratch and output contract for the optional shared expert
// epilogue. One zero-initialized counter per 32 output columns, exclusive to
// this stream. The last arriving CTA resets the counter for the next launch.
struct SharedOutput {
    uint32_t* arrivals = nullptr;
    uint8_t* fp8 = nullptr;
    uint8_t* scale = nullptr;
};

namespace dense {
using namespace ds41::z2b;

// Each warp owns five consecutive pairs. Warp 0 starts the dot while the
// other seven deposit native B fragments. Only the decode is parallel in K.
// A single barrier hands off pairs 5..39. No cross-warp partial sums.
template<bool BF16, bool SwiGLU>
__global__ __launch_bounds__(256, 2)
void coop8(const uint8_t* a, const uint8_t* sa, Z2bView w, const uint16_t* mid,
           void* out, unsigned m, unsigned split, SharedOutput shared) {
    constexpr unsigned cap = kBulkGroupMaxWords + 8;
    __shared__ __align__(16) uint32_t escapes[4][cap];
    __shared__ uint4 stage[70][32];
    const unsigned warp = threadIdx.x/32, lane = threadIdx.x%32;
    const unsigned tile = blockIdx.x, n = tile*8;
    const unsigned group = tile*4 + warp/2;
    const uint64_t pol = ptx::evict_first_pol();
    const uint32_t* panels = w.panels + size_t(tile)*80*kPanelWords;
    const unsigned b0 = __ldg(w.boff + group);
    const unsigned b1 = __ldg(w.boff + group+1);
    dev::BulkEscReader es;
    if (!(warp & 1))
        es.issue(escapes[warp/2], w.esc, b0, b1, lane, pol);
    else
        es.sm = escapes[warp/2] + (b0 == b1 ? 0 : (b0 & 3));
    unsigned cur = (warp & 1) ? __ldg(mid + group) : 0;
    dev::PanelPairRegs pairs[5];
    #pragma unroll
    for (unsigned i = 0; i < 5; ++i)
        pairs[i].load_fast_weft(panels, 10*warp+2*i, lane, pol);
    dev::MmaCtxSmall<true,true> mm{};
    if (!warp) mm.setup(a, sa, w, 0, m, n, 5120, 0, lane);
    ptx::cp_async_wait<0>();
    __syncthreads();
    float c[4]{};
    #pragma unroll
    for (unsigned i = 0; i < 5; ++i) {
        Words4 x, y;
        pairs[i].decode<true>(es, cur, true, w.t0, lane, pol, x, y);
        if (!warp) {
            mm.apply_pair(c, x, y, 2*i, true);
        } else {
            const unsigned p = (warp-1)*10 + 2*i;
            stage[p][lane] = make_uint4(x.x,x.y,x.z,x.w);
            stage[p+1][lane] = make_uint4(y.x,y.y,y.z,y.w);
        }
    }
    __syncthreads();
    if (!warp) {
        #pragma unroll 5
        for (unsigned p = 10; p < 80; p += 2) {
            const uint4 x = stage[p-10][lane], y = stage[p-9][lane];
            mm.apply_pair(c, Words4{x.x,x.y,x.z,x.w}, Words4{y.x,y.y,y.z,y.w}, p, true);
        }
        // Optional P12 QKV TX layout [M,Q] followed by [M,KV].
        // split=0 is a single row-major projection (including concatenated W1/W3).
        const bool right = split && n >= split;
        const unsigned stride = !split ? w.N : (right ? w.N-split : split);
        dev::store_tile16<BF16,true>(out, c, 0, m, n+2*(lane%4), stride,
                                    right ? (m-1)*split : 0, lane/4);
    }
    if constexpr (SwiGLU) {
        // Four gate and four up tiles contribute to each block of 32.
        // Match rt_shared_w1w3_swiglu_quant_144cta_p12_kernel, including
        // the BF16 rounding point and the global scratch publication fence.
        __shared__ int last;
        const unsigned nb = (n % split)/32;
        __threadfence();
        __syncthreads();
        if (!threadIdx.x) {
            last = (atomicAdd(shared.arrivals+nb,1u) == 7u);
            if (last) shared.arrivals[nb] = 0;
        }
        __syncthreads();
        if (!last || warp >= m) return;
        const unsigned idx = warp*split + nb*32 + lane;
        const float* gu = static_cast<const float*>(out);
        const float ga = __bfloat162float(__float2bfloat16_rn(decode_fused::detail::ld_cg_f32(gu+idx)));
        const float ua = __bfloat162float(__float2bfloat16_rn(decode_fused::detail::ld_cg_f32(gu+m*split+idx)));
        const float gate = fminf(ga,kSwiGluLimit);
        const float up = fmaxf(-kSwiGluLimit,fminf(ua,kSwiGluLimit));
        const float x = __bfloat162float(__float2bfloat16_rn(__fmul_rn(gate/(1.f+expf(-gate)),up)));
        float peak = fabsf(x);
        #pragma unroll
        for (int off = 16; off; off >>= 1)
            peak = fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,off));
        const uint8_t scale = decode_fused::detail::ue8m0_from_amax_fp8(peak);
        const float scaled = x * decode_fused::detail::ue8m0_to_inv_float(scale);
        shared.fp8[idx] = decode_fused::detail::float_to_fp8_e4m3(fmaxf(-448.f,fminf(448.f,scaled)));
        if (!lane) shared.scale[warp*(split/32)+nb] = scale;
    }
}

// Two independent row tiles per CTA. Size the escape scratch from the actual
// tensor. Constant group boundaries avoid the running group tests of seq16.
template<unsigned K, bool BF16>
__global__ __launch_bounds__(64, 8)
void wide(const uint8_t* a, const uint8_t* sa, Z2bView w, void* out,
          unsigned m, unsigned stride, unsigned groups) {
    extern __shared__ uint4 scratch[];
    constexpr unsigned P = K/64;
    constexpr bool even = (P%2 == 0);
    const unsigned warp = threadIdx.x/32, lane = threadIdx.x%32;
    const unsigned tile = blockIdx.x*2 + warp, n = tile*8;
    const unsigned g = tile*4;
    const unsigned b0 = __ldg(w.boff+g);
    const uint64_t pol = ptx::evict_first_pol();
    dev::BulkEscReader es;
    es.issue(reinterpret_cast<uint32_t*>(scratch)+warp*stride, w.esc, b0,
             __ldg(w.boff+g+4), lane, pol);
    dev::MmaCtxSmall<true,even> mm{};
    mm.setup(a, sa, w, 0, m, n, groups*K, (n/(w.N/groups))*K, lane);
    const uint32_t* panels = w.panels + size_t(tile)*P*kPanelWords;
    dev::PanelPairRegs pr;
    pr.load<true,even>(panels, 0, P, P, lane, pol);
    es.join<0>();
    float c[4]{};
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        unsigned begin, end;
        group_panels(P, i, begin, end);
        unsigned cur = (__ldg(w.boff+g+i)-b0)*32;
        #pragma unroll 2
        for (unsigned p = begin; p < end; p += 2) {
            const bool two = p+1 < P;
            const auto now = pr;
            if (p+2 < P) pr.load<true,even>(panels, p+2, P, P, lane, pol);
            Words4 x, y{};
            now.decode<even>(es, cur, two, w.t0, lane, pol, x, y);
            mm.apply_pair(c, x, y, p, two);
        }
    }
    dev::store_tile16<BF16,true>(out, c, 0, m, n+2*(lane%4), w.N, 0, lane/4);
}
} // namespace dense

// Plain projection or shared gate/up with the P12 epilogue. No PDL, RoPE
// or transport side effects. With SwiGLU, out holds both FP32 scratch planes.
// Unsupported inputs return cudaErrorInvalidValue before enqueueing any work.
template<bool BF16, bool SwiGLU = false>
inline cudaError_t launch_dense(const uint8_t* a, const uint8_t* sa, z2b::Z2bView w,
        void* out, unsigned m, cudaStream_t stream, const uint16_t* mid = nullptr,
        unsigned split = 0, unsigned groups = 1, SharedOutput shared = {}) {
    static_assert(!SwiGLU || !BF16);
    if constexpr (SwiGLU) {
        if (w.K != 5120 || !split || split != w.N/2 || split%32 || !shared.arrivals ||
            (uintptr_t(shared.arrivals)&3u) || !shared.fp8 || !shared.scale)
            return cudaErrorInvalidValue;
    }
    if (!a || !aligned_activation_scales(sa,w.K) || !out || !w.panels || !w.boff || !w.scale || !w.esc ||
        !weft_b32(w) || !m || m > 8 || !groups || groups > 2 || w.N%(32*groups) ||
        ((uintptr_t(a)|uintptr_t(out)|uintptr_t(w.scale)|uintptr_t(w.boff)) & 3) ||
        ((uintptr_t(w.panels)|uintptr_t(w.esc)) & 15)) return cudaErrorInvalidValue;
    if (w.K == 5120) {
        if (!mid || (uintptr_t(mid)&1) || groups != 1 || split >= w.N || split%8 ||
            w.max_group_words > z2b::kBulkGroupMaxWords) return cudaErrorInvalidValue;
        dense::coop8<BF16,SwiGLU><<<w.N/8,256,0,stream>>>(a,sa,w,mid,out,m,split,shared);
    } else {
        if (split || w.max_rowtile_words > z2b::kBulkRowTileLargeWords)
            return cudaErrorInvalidValue;
        const unsigned stride = (w.max_rowtile_words+6+3)&~3u;
        const size_t bytes = 2*stride*sizeof(uint32_t);
        auto run = [&](auto k) {
            dense::wide<decltype(k)::value,BF16><<<w.N/16,64,bytes,stream>>>(a,sa,w,out,m,stride,groups);
        };
        switch (w.K) {
        case 384:  run(std::integral_constant<unsigned,384>{}); break;
        case 576:  run(std::integral_constant<unsigned,576>{}); break;
        case 1280: run(std::integral_constant<unsigned,1280>{}); break;
        case 2048: run(std::integral_constant<unsigned,2048>{}); break;
        case 4096: run(std::integral_constant<unsigned,4096>{}); break;
        default: return cudaErrorInvalidValue;
        }
    }
    return cudaPeekAtLastError();
}
#endif
} // namespace ds41::p37d
