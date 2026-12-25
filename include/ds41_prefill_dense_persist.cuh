#pragma once
// Persistent MXFP8 x MXFP8 prefill GEMMs for the attention projections
// (wq_a + wkv, wq_b, wo_a + quant, wo_b), for three and four ranks.
//
// Same arithmetic as ds41_prefill_tma.cuh: one FP32 accumulator per output,
// fed by ascending K32 block-scaled MMAs, then the same BF16 / quant / wo_b
// epilogue: (s0+s1)+(s2+s3) for four ranks, (s0+s1)+s2 for three. wq_b leaves
// without its RoPE: the flash attention kernels apply it to the same rounded
// BF16 values (rope_q). Only scheduling differs:
//   - one CTA per SM walks many tiles; the TMA pipeline never drains, the next
//     tile is loading while the current one leaves through registers;
//   - such a CTA owns its SM until the last tile, so Ctx::ctas leaves a few SMs
//     to the communication kernels that run at the same time;
//   - the epilogue transposes inside the warp, so it needs no shared memory;
//   - block scales arrive by cp.async instead of blocking loads;
//   - rows past M cost no MMA (tail tiles).
#include "ds41_pack.h"
#include "ds41_prefill_dense_persist.hpp"
#include "ds41_prefill_tma.cuh"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace ds41::prefill_dense_p {

// Below this the production kernels win (too few tiles for 48 SMs).
inline constexpr int kMinRows = 512;
inline constexpr std::size_t kCounterBytes = 256;   // zeroed once; every launch leaves it zero
inline bool aligned(int mask, std::initializer_list<const void*> p) noexcept {
    std::uintptr_t v = 0;
    for (const void* q : p) v |= reinterpret_cast<std::uintptr_t>(q);
    return (v & static_cast<std::uintptr_t>(mask)) == 0;
}
#if defined(__CUDACC__)
#define DS41_PD_HD __host__ __device__ __forceinline__
#else
#define DS41_PD_HD inline
#endif
struct Tile { int idx, m, n, g; };

// Order: group, M block of gm tiles, wave of gn weight columns, full tiles, then
// the short M tail of those columns. One wave shares its weight tiles.
DS41_PD_HD Tile tile_at(int idx, int M, int MT, int nn, int gm, int gn) {
    const int nm = (M + MT - 1) / MT, per = nm * nn;
    Tile t; t.idx = idx; t.g = idx / per;
    int i = idx - t.g * per;
    const int b = i / (gm * nn), cur = (gm < nm - b * gm ? gm : nm - b * gm);
    i -= b * gm * nn;
    const int w = i / (cur * gn), cn = (gn < nn - w * gn ? gn : nn - w * gn);
    i -= w * cur * gn;
    const int full = cur - (b * gm + cur == nm && M % MT != 0);
    if (i < full * cn) { t.n = w * gn + i / full; t.m = b * gm + i % full; }
    else { t.n = w * gn + i - full * cn; t.m = nm - 1; }
    return t;
}

}  // namespace ds41::prefill_dense_p

#if defined(__CUDACC__)
namespace ds41::prefill_dense_p {

namespace tm = ds41::prefill_tma;

enum Out : int { kBf16 = 0, kQuant = 1, kF32 = 2 };
// How the K range is summed. The two-level sums need every partial from +0.0f, as each rank forms it.
enum Sum : int {
    kPlain = 0,    // one accumulator over all of K
    kFour  = 1,    // (s0+s1)+(s2+s3) over four equal K slices
    kFourA2a = 2,  // the same, slice q in columns 0..2047 of rows [q a_slice_rows, ..) of the wo_a all-to-all buffer
    kThree = 3,    // (s0+s1)+s2 over slices of k1, k1 and the remaining steps
    kTwo   = 4     // s0+s1 over slices of k1 steps
};

struct alignas(128) Args {
    CUtensorMap ta, tb, tb2;
    const uint8_t *as, *ws, *ws2;
    void *c, *c2;
    uint8_t* c_sc;
    int* ctr;                      // [2] claimed tiles, finished CTAs; zero between launches
    int base;                      // tiles handed out by blockIdx, the rest by the counter
    int M, N, N2, K;               // N2 > 0: second weight (wkv) behind the first
    int a_sc_stride, w_sc_stride;  // bytes per row / per 32-row block
    int groups, a_grp_cols, w_grp_rows;
    int c_stride, c_grp_cols;
    int c_sc_stride;               // bytes per output scale row (kQuant)
    int a_slice_rows;              // kFourA2a: rows between two slices
    int k1;                        // kThree, kTwo: steps of slices 0 and 1
    int gm, gn;                    // tile blocking: M tiles per block, N tiles per wave
    int zero;                      // 0; keeps a data dependency the compiler cannot drop
};

template <int MT, int NT, int KS, int ST>
struct alignas(128) Smem {
    alignas(128) uint4 a[ST][MT][KS / 16];
    alignas(128) uint4 b[ST][NT][KS / 16];
    alignas(16) uint32_t sfa[ST][MT];
    alignas(16) uint32_t sfb[ST][NT / 32];
    alignas(8) uint64_t mbar[ST];
    Tile q[4];                     // ring of this CTA's tiles, by ordinal
    int done[ST];                  // warps finished with the stage
    int e, iks;                    // next (tile ordinal, step) to load
};

__device__ __forceinline__ void cp_arrive_noinc(uint64_t* m) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(m));
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory");
}

__device__ __forceinline__ void cp4(void* s, const void* g) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(s));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(a), "l"(g) : "memory");
}

template <int MS, int NS, int KS, int KB, bool TAIL>
__device__ __forceinline__ void mma_kb(const uint4 (*sa)[KS / 16], const uint4 (*sb)[KS / 16],
    int wm, int wn, int lane, int rows, const uint32_t (&sf)[MS], uint32_t s0, uint32_t s1,
    float (&d0)[MS][NS], float (&d1)[MS][NS], float (&d2)[MS][NS], float (&d3)[MS][NS]) {
    constexpr int AB = MS == 6 ? 3 : MS;   // A fragments held at once (register budget)
    const int ar = wm + (lane & 15), ac = KB * 2 + (lane >> 4);
    const int br = wn + ((lane >> 4) * 8) + (lane & 7), bc = KB * 2 + ((lane >> 3) & 1);
    #pragma unroll
    for (int m0 = 0; m0 < MS; m0 += AB) if (!TAIL || m0 * 16 < rows) {
        uint32_t a0[AB], a1[AB], a2[AB], a3[AB];
        #pragma unroll
        for (int j = 0; j < AB; ++j) {
            const int r = ar + (m0 + j) * 16;
            if (!TAIL || (m0 + j) * 16 < rows)
                tm::tma_ldmatrix_x4(a0[j], a1[j], a2[j], a3[j], &sa[r][tm::tma_swz_c<KS>(r, ac)]);
        }
        uint32_t b0, b1, b2, b3;
        tm::tma_ldmatrix_x4(b0, b1, b2, b3, &sb[br][tm::tma_swz_c<KS>(br, bc)]);
        #pragma unroll
        for (int nb = 0; nb < NS / 2; ++nb) {
            uint32_t e0, e1, e2, e3;
            if (nb + 1 < NS / 2) {
                const int r = br + (nb + 1) * 16;
                tm::tma_ldmatrix_x4(e0, e1, e2, e3, &sb[r][tm::tma_swz_c<KS>(r, bc)]);
            }
            const uint32_t sp = nb < 2 ? s0 : s1;
            #pragma unroll
            for (int j = 0; j < AB; ++j) if (!TAIL || (m0 + j) * 16 < rows) {
                const int mi = m0 + j;
                tm::tma_mma_m16n8k32_e4m3_e4m3_bid<KB>(d0[mi][nb*2], d1[mi][nb*2], d2[mi][nb*2], d3[mi][nb*2], a0[j], a1[j], a2[j], a3[j], b0, b1, sf[mi], sp);
                tm::tma_mma_m16n8k32_e4m3_e4m3_bid<KB>(d0[mi][nb*2+1], d1[mi][nb*2+1], d2[mi][nb*2+1], d3[mi][nb*2+1], a0[j], a1[j], a2[j], a3[j], b2, b3, sf[mi], sp);
            }
            if (nb + 1 < NS / 2) { b0 = e0; b1 = e1; b2 = e2; b3 = e3; }
        }
    }
}

// Last K32 block of a stage: every fragment is loaded up front, so the stage can
// be given back while its MMAs still run. loaded(x): x depends on all loads;
// later(): a few MMAs on, when the release counter has come back.
template <int MS, int NS, int KS, int KB, class FA, class FB>
__device__ __forceinline__ void mma_kb_last(const uint4 (*sa)[KS / 16], const uint4 (*sb)[KS / 16],
    int wm, int wn, int lane, const uint32_t (&sf)[MS], uint32_t s0, uint32_t s1,
    float (&d0)[MS][NS], float (&d1)[MS][NS], float (&d2)[MS][NS], float (&d3)[MS][NS], FA&& loaded, FB&& later) {
    const int ar = wm + (lane & 15), ac = KB * 2 + (lane >> 4);
    const int br = wn + ((lane >> 4) * 8) + (lane & 7), bc = KB * 2 + ((lane >> 3) & 1);
    uint32_t a0[MS], a1[MS], a2[MS], a3[MS], b0[NS / 2], b1[NS / 2], b2[NS / 2], b3[NS / 2], x = 0u;
    #pragma unroll
    for (int j = 0; j < MS; ++j) { const int r = ar + j * 16; tm::tma_ldmatrix_x4(a0[j], a1[j], a2[j], a3[j], &sa[r][tm::tma_swz_c<KS>(r, ac)]); }
    #pragma unroll
    for (int j = 0; j < NS / 2; ++j) { const int r = br + j * 16; tm::tma_ldmatrix_x4(b0[j], b1[j], b2[j], b3[j], &sb[r][tm::tma_swz_c<KS>(r, bc)]); }
    #pragma unroll
    for (int j = 0; j < MS; ++j) x ^= a0[j];
    #pragma unroll
    for (int j = 0; j < NS / 2; ++j) x ^= b0[j];
    loaded(x);
    #pragma unroll
    for (int nb = 0; nb < NS / 2; ++nb) {
        const uint32_t sp = nb < 2 ? s0 : s1;
        #pragma unroll
        for (int mi = 0; mi < MS; ++mi) {
            tm::tma_mma_m16n8k32_e4m3_e4m3_bid<KB>(d0[mi][nb*2], d1[mi][nb*2], d2[mi][nb*2], d3[mi][nb*2], a0[mi], a1[mi], a2[mi], a3[mi], b0[nb], b1[nb], sf[mi], sp);
            tm::tma_mma_m16n8k32_e4m3_e4m3_bid<KB>(d0[mi][nb*2+1], d1[mi][nb*2+1], d2[mi][nb*2+1], d3[mi][nb*2+1], a0[mi], a1[mi], a2[mi], a3[mi], b2[nb], b3[nb], sf[mi], sp);
        }
        if (nb == 0) later();
    }
}

// 4x4 word transpose over lanes t = 0..3: w[j] of lane t becomes w[t] of lane j.
__device__ __forceinline__ void transpose4(uint32_t (&w)[4], int t) {
    #pragma unroll
    for (int b = 1; b <= 2; b <<= 1) {
        const bool hi = t & b;
        #pragma unroll
        for (int i = 0; i < 4; ++i) if (!(i & b)) {
            const uint32_t keep = hi ? w[i | b] : w[i], send = hi ? w[i] : w[i | b];
            const uint32_t got = __shfl_xor_sync(0xFFFFFFFFu, send, b);
            w[i] = hi ? got : keep; w[i | b] = hi ? keep : got;
        }
    }
}

template <int MS, int NS, int OUT>
__device__ __forceinline__ void emit_rows(const float (&x)[MS][NS], const float (&y)[MS][NS], int mi, int row,
    int col, int lane, const Args& p, void* c, int stride, uint64_t ef) {
    const bool ok = row < p.M;           // lanes of one warp may disagree: guard stores only
    const int t = lane & 3;
    if constexpr (OUT == kQuant) {
        #pragma unroll
        for (int blk = 0; blk < NS / 4; ++blk) {
            float f[8], amax = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 v = __bfloat1622float2(__floats2bfloat162_rn(x[mi][blk*4+j], y[mi][blk*4+j]));
                f[j*2] = v.x; f[j*2+1] = v.y;
                amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
            }
            // rows live in lanes g*4..g*4+3
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            const uint8_t s = tm::tma_ue8m0_from_amax_fp8(amax);
            const float inv = tm::tma_ue8m0_to_inv_float(s);
            uint32_t h[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                h[j] = __nv_cvt_float2_to_fp8x2(make_float2(fmaxf(-448.0f, fminf(448.0f, f[j*2] * inv)),
                    fmaxf(-448.0f, fminf(448.0f, f[j*2+1] * inv))), __NV_SATFINITE, __NV_E4M3);
            }
            // lane t leaves with bytes 8t..8t+7 of the block
            transpose4(h, t);
            uint8_t* dst = static_cast<uint8_t*>(c) + static_cast<size_t>(row) * stride + col + blk * 32 + t * 8;
            if (ok) *reinterpret_cast<uint2*>(dst) = make_uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
            if (ok && t == 0) p.c_sc[static_cast<size_t>(row) * p.c_sc_stride + ((col + blk * 32) >> 5)] = s;
        }
    } else if constexpr (OUT == kF32) {
        #pragma unroll
        for (int j = 0; j < NS; ++j)
            if (ok) *reinterpret_cast<float2*>(static_cast<float*>(c) + static_cast<size_t>(row) * stride + col + j * 8 + t * 2) =
                make_float2(x[mi][j], y[mi][j]);
    } else {
        #pragma unroll
        for (int blk = 0; blk < NS / 4; ++blk) {
            uint32_t w[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __nv_bfloat162 v = __floats2bfloat162_rn(x[mi][blk*4+j], y[mi][blk*4+j]);
                w[j] = *reinterpret_cast<const uint32_t*>(&v);
            }
            transpose4(w, t);
            if (ok) tm::tma_st_u4_pol(reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(c) +
                static_cast<size_t>(row) * stride + col + blk * 32 + t * 8),
                make_uint4(w[0], w[1], w[2], w[3]), ef);
        }
    }
}

// CTA-scope release-acquire atomicAdd on shared memory for producer-warp handoff of sm.e / sm.iks / sm.q.
__device__ __forceinline__ int atomic_add_shared_acq_rel_cta(int* smem_ptr, int val) {
    int old = 0;
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("atom.acq_rel.cta.shared::cta.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(addr), "r"(val) : "memory");
    return old;
}

// C4: how K is summed (Sum), partials in registers. TS: rows past M skip their MMAs.
// No CTA-wide barriers (one drains the MMA pipe: 5 % at K128 steps of 64x64 per
// warp, 12 % at 64x32). A warp waits only for the stage it reads; the last
// warp to leave a stage refills it. Refills are serial: the next one needs the
// current refiller to finish one more step first.
template <int MT, int NT, int KS, int ST, int OUT, int C4, int W, bool TS>
__global__ __launch_bounds__(W * 32, 1) void persist_kernel(const __grid_constant__ Args p) {
    constexpr int MW = W == 12 ? 3 : 2, NW = W / MW;
    constexpr int MS = MT / MW / 16, NS = NT / NW / 8;   // MMA tiles per warp
    constexpr uint32_t kTx = (MT + NT) * KS;
    using S = Smem<MT, NT, KS, ST>;
    static_assert(sizeof(S) <= 101376u, "smem");
    extern __shared__ uint8_t dyn[];
    S& sm = *reinterpret_cast<S*>(dyn);

    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = (wid / NW) * (MT / MW), wn = (wid % NW) * (NT / NW);
    const int nqa = p.N / NT, nn = nqa + p.N2 / NT;
    const int total = ((p.M + MT - 1) / MT) * nn * p.groups;
    const int ksteps = p.K / KS;
    const uint64_t ef = tm::tma_evict_first_pol(), el = tm::tma_evict_last_pol();

    if (tid < ST) { tm::tma_mbar_init(&sm.mbar[tid], 33u); sm.done[tid] = 0; }
    if (tid == 0) { const int f = int(blockIdx.x) < p.base ? int(blockIdx.x) : p.base + atomicAdd(p.ctr, 1);
        Tile x; x.idx = f; x.m = x.n = x.g = 0; if (f < total) x = tile_at(f, p.M, MT, nn, p.gm, p.gn); sm.q[0] = x; sm.e = 0; sm.iks = 0; }
    __syncthreads();

    auto issue_t = [&](auto st_c) {        // one warp, all lanes
        constexpr int st = std::decay_t<decltype(st_c)>::value;
        const int e = sm.e, iks = sm.iks;
        const Tile in = sm.q[e & 3];
        if (in.idx >= total) {
            if (iks == 0) {                // publish the end marker in q
                tm::tma_mbar_arrive(&sm.mbar[st]);
                if (lane == 0) tm::tma_mbar_arrive(&sm.mbar[st]);
                asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
                if (lane == 0) sm.iks = 1;
            }
            return;
        }
        const bool kv = in.n >= nqa;
        const int n0 = (kv ? in.n - nqa : in.n) * NT + in.g * p.w_grp_rows, m0 = in.m * MT;
        const int kw = iks * KS, k4 = kw >> 7 << 2;
        int ka = in.g * p.a_grp_cols + kw, ar = 0, a4 = k4;   // ar: first row of the slice
        if constexpr (C4 == kFourA2a) { ar = (kw >> 11) * p.a_slice_rows; ka = kw & 2047; a4 = ka >> 7 << 2; }
        if (lane == 0) {
            tm::tma_fence_proxy_async_shared();
            tm::tma_mbar_arrive_expect_tx(&sm.mbar[st], kTx);
            tm::tma_load_2d_hint(&sm.a[st][0][0], &p.ta, ka, ar + m0, &sm.mbar[st], el);
            tm::tma_load_2d_hint(&sm.b[st][0][0], kv ? &p.tb2 : &p.tb, kw, n0, &sm.mbar[st], C4 || OUT == kF32 ? ef : el);
        }
        // No row past M is stored. Its FP8 is zero, or part of the next slice (kFourA2a).
        const uint8_t* s = p.as + ((in.g * p.a_grp_cols) >> 5) + a4;
        if constexpr (C4 == kFourA2a) s += static_cast<size_t>(ar) * p.a_sc_stride;
        #pragma unroll
        for (int j = 0; j < MT / 32; ++j)
            cp4(&sm.sfa[st][j * 32 + lane], s + static_cast<size_t>(min(m0 + j * 32 + lane, p.M - 1)) * p.a_sc_stride);
        if (lane < NT / 32)
            cp4(&sm.sfb[st][lane], (kv ? p.ws2 : p.ws) + static_cast<size_t>((n0 >> 5) + lane) * p.w_sc_stride + k4);
        cp_arrive_noinc(&sm.mbar[st]);
        if (lane == 0) {
            if (iks == ksteps - 2) {       // claim the next tile
                const int nxt = p.base + atomicAdd(p.ctr, 1);
                Tile x; x.idx = nxt; x.m = x.n = x.g = 0;
                if (nxt < total) x = tile_at(nxt, p.M, MT, nn, p.gm, p.gn);
                sm.q[(e + 1) & 3] = x;
            }
        }
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        if (lane == 0) { sm.iks = iks + 1 == ksteps ? 0 : iks + 1; sm.e = e + (iks + 1 == ksteps); }
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    };
    auto issue = [&](int st) {
        if (st == 0) issue_t(std::integral_constant<int, 0>{});
        else if (ST == 2 || st == 1) issue_t(std::integral_constant<int, 1>{});
        else issue_t(std::integral_constant<int, ST - 1>{});
    };
    static_assert(ST == 2 || ST == 3);
    if (wid == 0) {
        #pragma unroll
        for (int s = 0; s < ST; ++s) issue(s);
    }

    int cur = 0;
    uint32_t phase = 0;
    float d0[MS][NS], d1[MS][NS], d2[MS][NS], d3[MS][NS];

    auto run_k = [&](int steps, int rows, float (&x0)[MS][NS], float (&x1)[MS][NS], float (&x2)[MS][NS], float (&x3)[MS][NS]) {
        #pragma unroll
        for (int mi = 0; mi < MS; ++mi)
            #pragma unroll
            for (int ni = 0; ni < NS; ++ni) x0[mi][ni] = x1[mi][ni] = x2[mi][ni] = x3[mi][ni] = 0.f;
        #pragma unroll 1
        for (int k = 0; k < steps; ++k) {
            tm::tma_mbar_wait(&sm.mbar[cur], phase);
            uint32_t sf[MS];
            const int sh = KS == 64 ? ((k & 1) << 4) : 0;
            #pragma unroll
            for (int mi = 0; mi < MS; ++mi) sf[mi] = sm.sfa[cur][wm + mi * 16 + g + ((t & 1) << 3)] >> sh;
            const uint32_t s0 = sm.sfb[cur][wn >> 5] >> sh, s1 = NS == 8 ? sm.sfb[cur][(wn >> 5) + 1] >> sh : s0;
            auto half = [&](auto hi) {
                constexpr int B = std::decay_t<decltype(hi)>::value;
                if (rows >= MT / MW || !TS) {
                    if (rows > 0) mma_kb<MS, NS, KS, B, false>(sm.a[cur], sm.b[cur], wm, wn, lane, rows, sf, s0, s1, x0, x1, x2, x3);
                } else if (rows > 0) mma_kb<MS, NS, KS, B, true>(sm.a[cur], sm.b[cur], wm, wn, lane, rows, sf, s0, s1, x0, x1, x2, x3);
            };
            int n = 0;
            auto loaded = [&](uint32_t x) { if (lane == 0) n = atomic_add_shared_acq_rel_cta(&sm.done[cur], 1 + static_cast<int>(x & static_cast<uint32_t>(p.zero))); };
            auto later = [&] {
                if (__shfl_sync(0xFFFFFFFFu, n, 0) == W - 1) {
                    asm volatile("fence.acq_rel.cta;" ::: "memory");
                    if (lane == 0) sm.done[cur] = 0;
                    issue(cur);
                }
            };
            constexpr int LK = KS / 32 - 1;
            half(std::integral_constant<int, 0>{});
            if constexpr (KS == 128) { half(std::integral_constant<int, 1>{}); half(std::integral_constant<int, 2>{}); }
            const bool full = rows >= MT / MW || (!TS && rows > 0);
            if (full) {
                mma_kb_last<MS, NS, KS, LK>(sm.a[cur], sm.b[cur], wm, wn, lane, sf, s0, s1, x0, x1, x2, x3, loaded, later);
            } else {
                half(std::integral_constant<int, LK>{});
                tm::tma_fence_proxy_async_shared();
                asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
                loaded(0u); later();
            }
            if (++cur == ST) { cur = 0; phase ^= 1u; }
        }
    };

    #pragma unroll 1
    for (int i = 0;; ++i) {
        tm::tma_mbar_wait(&sm.mbar[cur], phase);   // q[i] travels with the tile's first stage
        if (sm.q[i & 3].idx >= total) break;
        const int rows = p.M - sm.q[i & 3].m * MT - wm;
        if constexpr (C4 == kFour || C4 == kFourA2a) {
            float a0[MS][NS], a1[MS][NS], a2[MS][NS], a3[MS][NS];
            float b0[MS][NS], b1[MS][NS], b2[MS][NS], b3[MS][NS];
            const int q = ksteps >> 2;
            run_k(q, rows, a0, a1, a2, a3);
            run_k(q, rows, d0, d1, d2, d3);
            #pragma unroll
            for (int mi = 0; mi < MS; ++mi)
                #pragma unroll
                for (int ni = 0; ni < NS; ++ni) {
                    a0[mi][ni] = __fadd_rn(a0[mi][ni], d0[mi][ni]); a1[mi][ni] = __fadd_rn(a1[mi][ni], d1[mi][ni]);
                    a2[mi][ni] = __fadd_rn(a2[mi][ni], d2[mi][ni]); a3[mi][ni] = __fadd_rn(a3[mi][ni], d3[mi][ni]);
                }
            run_k(q, rows, b0, b1, b2, b3);
            run_k(q, rows, d0, d1, d2, d3);
            #pragma unroll
            for (int mi = 0; mi < MS; ++mi)
                #pragma unroll
                for (int ni = 0; ni < NS; ++ni) {
                    d0[mi][ni] = __fadd_rn(a0[mi][ni], __fadd_rn(b0[mi][ni], d0[mi][ni]));
                    d1[mi][ni] = __fadd_rn(a1[mi][ni], __fadd_rn(b1[mi][ni], d1[mi][ni]));
                    d2[mi][ni] = __fadd_rn(a2[mi][ni], __fadd_rn(b2[mi][ni], d2[mi][ni]));
                    d3[mi][ni] = __fadd_rn(a3[mi][ni], __fadd_rn(b3[mi][ni], d3[mi][ni]));
                }
        } else if constexpr (C4 == kThree || C4 == kTwo) {   // no missing partial: adding +0.0f would lose a -0.0f
            float a0[MS][NS], a1[MS][NS], a2[MS][NS], a3[MS][NS];
            run_k(p.k1, rows, a0, a1, a2, a3);
            #pragma unroll 1
            for (int q = 1; q < (C4 == kTwo ? 2 : 3); ++q) {
                run_k(q == 1 ? p.k1 : ksteps - 2 * p.k1, rows, d0, d1, d2, d3);
                #pragma unroll
                for (int mi = 0; mi < MS; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < NS; ++ni) {
                        a0[mi][ni] = __fadd_rn(a0[mi][ni], d0[mi][ni]); a1[mi][ni] = __fadd_rn(a1[mi][ni], d1[mi][ni]);
                        a2[mi][ni] = __fadd_rn(a2[mi][ni], d2[mi][ni]); a3[mi][ni] = __fadd_rn(a3[mi][ni], d3[mi][ni]);
                    }
            }
            #pragma unroll
            for (int mi = 0; mi < MS; ++mi)
                #pragma unroll
                for (int ni = 0; ni < NS; ++ni) {
                    d0[mi][ni] = a0[mi][ni]; d1[mi][ni] = a1[mi][ni]; d2[mi][ni] = a2[mi][ni]; d3[mi][ni] = a3[mi][ni];
                }
        } else {
            run_k(ksteps, rows, d0, d1, d2, d3);
        }
        const Tile at = sm.q[i & 3];
        const bool kv = at.n >= nqa;
        const int col = (kv ? at.n - nqa : at.n) * NT + wn + at.g * p.c_grp_cols;
        void* c = kv ? p.c2 : p.c;
        const int stride = kv ? p.N2 : p.c_stride;
        #pragma unroll
        for (int mi = 0; mi < MS; ++mi) if (mi * 16 < rows) {
            const int row = at.m * MT + wm + mi * 16 + g;
            emit_rows<MS, NS, OUT>(d0, d1, mi, row, col, lane, p, c, stride, ef);
            emit_rows<MS, NS, OUT>(d2, d3, mi, row + 8, col, lane, p, c, stride, ef);
        }
    }
    // Every claim of this CTA is done: the last CTA out clears the counters.
    if (tid == 0 && atomicAdd(p.ctr + 1, 1) == int(gridDim.x) - 1) { p.ctr[0] = 0; p.ctr[1] = 0; }
}

// One warp per row versions of rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<false>
// (D = 1280) and rt_kv_win_norm_rope_mxfp8_emit_kernel (D = 512, no BF16 copy).
// Same FP64 reduction tree per 32 x 8 elements, same rounding points; the FP64
// square root runs in one lane instead of 256.
__device__ __forceinline__ double sq_tree(const uint4& v) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    float q = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[k]));
        q = fmaf(f.x, f.x, fmaf(f.y, f.y, q));
    }
    double s = static_cast<double>(q);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, o);
    return s;
}

template <bool KV>
__global__ void norm_rows_kernel(const __nv_bfloat16* __restrict__ x, const void* __restrict__ w, uint32_t w_dtype,
    const int32_t* __restrict__ pos, const float* __restrict__ freqs, uint8_t* __restrict__ out, uint8_t* __restrict__ out_sc,
    int M, float eps) {
    constexpr int D = KV ? 512 : 1280, J = D / 256, OUT_ROW = KV ? 528 : D, SC_ROW = KV ? 528 : D / 32;
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = lane & 3;
    if (m >= M) return;
    const uint4* xm = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * D) + lane;
    uint4 v[J];
    double s[J];
    #pragma unroll
    for (int j = 0; j < J; ++j) v[j] = __ldg(xm + j * 32);
    #pragma unroll
    for (int j = 0; j < J; ++j) s[j] = sq_tree(v[j]);
    float inv = 0.f;
    if (lane == 0) {
        double tot;
        if constexpr (KV) tot = s[0] + s[1];
        else tot = ((s[0] + s[1]) + (s[2] + s[3])) + s[4];
        inv = static_cast<float>(1.0 / sqrt(tot / static_cast<double>(D) + static_cast<double>(eps)));
    }
    inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
    uint8_t* o = out + static_cast<size_t>(m) * OUT_ROW;
    uint8_t* os = (KV ? out + 512 : out_sc) + static_cast<size_t>(m) * SC_ROW;
    #pragma unroll
    for (int j = 0; j < J; ++j) {
        const int col = (j * 32 + lane) * 8;
        const uint32_t xw[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
        uint4 wv = make_uint4(0, 0, 0, 0);
        const bool bf = w_dtype == ds41::pack::DTYPE_BF16;
        if (bf) wv = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(w) + col));
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        float f[8], amax = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw[k]));
            float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww[k]));
            if (!bf) b = make_float2(__ldg(static_cast<const float*>(w) + col + 2 * k), __ldg(static_cast<const float*>(w) + col + 2 * k + 1));
            float2 y = __bfloat1622float2(__floats2bfloat162_rn(b.x * (a.x * inv), b.y * (a.y * inv)));
            if constexpr (KV) if (j == 1 && lane >= 24) {
                float sn, cs;
                ds41::prim::sincosf_exact_nostack(static_cast<float>(pos[m]) * __ldg(freqs + (lane - 24) * 4 + k), &sn, &cs);
                y = __bfloat1622float2(__floats2bfloat162_rn(__fmaf_rn(y.x, cs, -__fmul_rn(y.y, sn)), __fmaf_rn(y.x, sn, __fmul_rn(y.y, cs))));
            }
            f[2 * k] = y.x; f[2 * k + 1] = y.y;
            amax = fmaxf(amax, fmaxf(fabsf(y.x), fabsf(y.y)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        const uint8_t sc = tm::tma_ue8m0_from_amax_fp8(amax);
        const float is = tm::tma_ue8m0_to_inv_float(sc);
        uint32_t q[2] = {0u, 0u};
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            q[k >> 2] |= static_cast<uint32_t>(tm::tma_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f[k] * is)))) << ((k & 3) * 8);
        *reinterpret_cast<uint2*>(o + col) = make_uint2(q[0], q[1]);
        if (t == 0) os[col >> 5] = sc;
    }
}

inline bool map2d(CUtensorMap& m, const void* p, int cols, int rows, int stride, int bc, int br) {
    return tm::encode_tma_2d_u8_cached(m, p, cols, rows, stride, bc, br,
        bc == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
}

template <int MT, int NT, int KS, int ST, int OUT, int C4, int W, bool TS>
inline cudaError_t launch(Args p, int ctas, cudaStream_t st) {
    auto* k = persist_kernel<MT, NT, KS, ST, OUT, C4, W, TS>;
    constexpr size_t sz = sizeof(Smem<MT, NT, KS, ST>);
    tm::ensure_dyn_smem_attr(k, sz);
    const int total = ((p.M + MT - 1) / MT) * ((p.N + p.N2) / NT) * p.groups;
    p.base = std::min(total, ctas);         // one CTA per SM
    k<<<p.base, W * 32, sz, st>>>(p);
    return cudaPeekAtLastError();
}

// ---------------------------------------------------------------------------
// Production entry points. false = not applicable, the caller runs the old
// kernel. FP8 pointers must be 16-byte and scale pointers 4-byte aligned.
// Weight row offsets are multiples of 32. The row caps keep one block of
// activations near the 19 MB that were measured with 2304 rows of wo_b.
// ---------------------------------------------------------------------------
inline bool ready(const Ctx& cx, int M) noexcept { return cx.ctr != nullptr && cx.ctas > 0 && M >= kMinRows; }
inline Args base_args(int M, const Ctx& cx, int gm, int gn) {
    Args a{};
    a.M = M; a.ctr = cx.ctr; a.gm = gm; a.gn = gn; a.groups = 1;
    return a;
}

// wq_a (N_q columns) and wkv (N_kv columns) from one activation.
inline bool try_wq_a_wkv(const Ctx& cx, const uint8_t* x, const uint8_t* xs, const uint8_t* wq, const uint8_t* wqs, __nv_bfloat16* q, int N_q,
    const uint8_t* wkv, const uint8_t* wkvs, __nv_bfloat16* kv, int N_kv, int M, int K, cudaStream_t st) {
    if (!cx.on(kQkv) || !ready(cx, M) || (N_q & 127) || (N_kv & 127) || (K & 127) || !aligned(15, {x, wq, wkv, q, kv}) || !aligned(3, {xs, wqs, wkvs})) return false;
    Args a = base_args(M, cx, block_tiles(M, 192, 12), (N_q + N_kv) / 128);
    if (!map2d(a.ta, x, K, M, K, 128, 192) || !map2d(a.tb, wq, K, N_q, K, 128, 128) || !map2d(a.tb2, wkv, K, N_kv, K, 128, 128)) return false;
    a.as = xs; a.ws = wqs; a.ws2 = wkvs; a.c = q; a.c2 = kv; a.N = N_q; a.N2 = N_kv; a.K = K; a.a_sc_stride = a.w_sc_stride = K / 32; a.c_stride = N_q;
    return launch<192, 128, 128, 2, kBf16, kPlain, 12, true>(a, cx.ctas, st) == cudaSuccess;
}

// Rows [w_row_off, w_row_off + N) of wq_b WITHOUT the tail-64 RoPE: the flash attention launch
// that reads q must set rope_q.
inline bool try_wq_b_no_rope(const Ctx& cx, const uint8_t* x, const uint8_t* xs, const uint8_t* w, const uint8_t* ws, __nv_bfloat16* q,
    int M, int N, int K, int w_row_off, cudaStream_t st) {
    if (!cx.on(kWqb) || !ready(cx, M) || (N & 255) || (K & 127) || (w_row_off & 31)) return false;
    w += static_cast<size_t>(w_row_off) * K; ws += static_cast<size_t>(w_row_off >> 5) * (K / 32);
    if (!aligned(15, {x, w, q}) || !aligned(3, {xs, ws})) return false;
    Args a = base_args(M, cx, block_tiles(M, 128, 48), 4);
    if (!map2d(a.ta, x, K, M, K, 128, 128) || !map2d(a.tb, w, K, N, K, 128, 256)) return false;
    a.as = xs; a.ws = ws; a.c = q; a.N = N; a.K = K; a.a_sc_stride = a.w_sc_stride = K / 32; a.c_stride = N;
    return launch<128, 256, 128, 2, kBf16, kPlain, 8, true>(a, cx.ctas, st) == cudaSuccess;
}

// Grouped wo_a: group g maps activation columns [g K, (g+1) K) with weight rows
// w_row_off + [g N, (g+1) N) to output columns [g N, (g+1) N), quantized per 32 columns.
// o_stride and os_stride: bytes per row of o and os.
inline bool try_wo_a(const Ctx& cx, const uint8_t* x, const uint8_t* xs, const uint8_t* w, const uint8_t* ws, uint8_t* o, uint8_t* os,
    int M, int N, int K, int groups, int w_row_off, int o_stride, int os_stride, cudaStream_t st) {
    if (!cx.on(kWoa) || !ready(cx, M) || (N & 255) || (K & 127) || (w_row_off & 31) || (o_stride & 7)) return false;
    w += static_cast<size_t>(w_row_off) * K; ws += static_cast<size_t>(w_row_off >> 5) * (K / 32);
    if (!aligned(15, {x, w, o}) || !aligned(3, {xs, ws})) return false;
    Args a = base_args(M, cx, 12, N / 256);
    const int ak = K * groups;
    if (!map2d(a.ta, x, ak, M, ak, 128, 128) || !map2d(a.tb, w, K, N * groups, K, 128, 256)) return false;
    a.as = xs; a.ws = ws; a.c = o; a.c_sc = os; a.N = N; a.K = K; a.a_sc_stride = ak / 32; a.w_sc_stride = K / 32;
    a.groups = groups; a.a_grp_cols = K; a.w_grp_rows = N; a.c_stride = o_stride; a.c_sc_stride = os_stride; a.c_grp_cols = N;
    return launch<128, 256, 128, 2, kQuant, kPlain, 8, true>(a, cx.ctas, st) == cudaSuccess;
}

// The two groups of a four-rank shard straight into the wo_a all-to-all buffer, with the padding rows
// of launch_p15k_wo_a_quant_sp_a2a: rows [M, 4 m_stride) get zero FP8 and scale 0x7F.
inline constexpr int kA2aRow = 2112, kA2aFp8 = 2048;
inline bool try_wo_a_a2a(const Ctx& cx, const uint8_t* x, const uint8_t* xs, const uint8_t* w, const uint8_t* ws, uint8_t* tx,
    int M, int m_stride, int w_row_off, cudaStream_t st) {
    if (!try_wo_a(cx, x, xs, w, ws, tx, tx + kA2aFp8, M, 1024, 4096, 2, w_row_off, kA2aRow, kA2aRow, st)) return false;
    const int pad = 4 * m_stride - M;
    uint8_t* end = tx + static_cast<size_t>(M) * kA2aRow;
    return pad <= 0 || (cudaMemset2DAsync(end, kA2aRow, 0, kA2aFp8, pad, st) == cudaSuccess &&
                        cudaMemset2DAsync(end + kA2aFp8, kA2aRow, 0x7F, kA2aRow - kA2aFp8, pad, st) == cudaSuccess);
}

// wo_b (N rows of 8192 columns) over the contiguous wo_a output of all eight groups, summed as `world`
// ranks would before the BF16 rounding: slices of 4096 columns, of 3072, 3072 and 2048, or of 2048.
inline bool try_wo_b(const Ctx& cx, int world, const uint8_t* x, const uint8_t* xs, const uint8_t* w, const uint8_t* ws, __nv_bfloat16* o,
    int M, int N, cudaStream_t st) {
    constexpr int K = tp::kOMidDim;
    if (!cx.on(kWob) || !ready(cx, M) || world < 2 || world > 4 || (N & 127) || !aligned(15, {x, w, o}) || !aligned(3, {xs, ws})) return false;
    // Three weight columns at a time, all rows of a block.
    Args a = base_args(M, cx, block_tiles(M, 128, 18), 3);
    if (!map2d(a.ta, x, K, M, K, 128, 128) || !map2d(a.tb, w, K, N, K, 128, 128)) return false;
    a.as = xs; a.ws = ws; a.c = o; a.N = N; a.K = K; a.a_sc_stride = a.w_sc_stride = K / 32; a.c_stride = N;
    a.k1 = static_cast<int>(tp::o_mid_range(0, world).size()) / 128;
    return (world == 2 ? launch<128, 128, 128, 3, kBf16, kTwo, 8, false>(a, cx.ctas, st)
          : world == 3 ? launch<128, 128, 128, 3, kBf16, kThree, 8, false>(a, cx.ctas, st)
                       : launch<128, 128, 128, 3, kBf16, kFour, 8, false>(a, cx.ctas, st)) == cudaSuccess;
}

// The same for four ranks from the received all-to-all buffer: [4, m_stride, 2112], slice q from rank q.
inline bool try_wo_b_a2a(const Ctx& cx, const uint8_t* rx, const uint8_t* w, const uint8_t* ws, __nv_bfloat16* o,
    int M, int m_stride, int N, cudaStream_t st) {
    constexpr int K = tp::kOMidDim;
    if (!cx.on(kWob) || !ready(cx, M) || M > m_stride || (N & 127) || !aligned(15, {rx, w, o}) || !aligned(3, {ws})) return false;
    Args a = base_args(M, cx, block_tiles(M, 128, 18), 3);
    if (!map2d(a.ta, rx, kA2aFp8, 4 * m_stride, kA2aRow, 128, 128) || !map2d(a.tb, w, K, N, K, 128, 128)) return false;
    a.as = rx + kA2aFp8; a.a_sc_stride = kA2aRow; a.a_slice_rows = m_stride;
    a.ws = ws; a.w_sc_stride = K / 32; a.c = o; a.N = N; a.K = K; a.c_stride = N;
    return launch<128, 128, 128, 3, kBf16, kFourA2a, 8, false>(a, cx.ctas, st) == cudaSuccess;
}

// One accumulator over K columns of the weight from w_col_off on, w_cols per stored row: one rank's FP32
// partial of wo_b, or the whole wo_b of a single rank. That one may leave as BF16 (out_bf16), the FP32 values rounded.
inline bool try_wo_b_partial(const Ctx& cx, const uint8_t* x, const uint8_t* xs, const uint8_t* w, const uint8_t* ws, void* o,
    int M, int N, int K, int w_col_off, int w_cols, cudaStream_t st, bool out_bf16 = false) {
    if (!cx.on(kWob) || !ready(cx, M) || (N & 255) || (K & 127) || (w_col_off & 127) || (w_cols & 127)) return false;
    w += w_col_off; ws += w_col_off / 32;
    if (!aligned(15, {x, w, o}) || !aligned(3, {xs, ws})) return false;
    // No partials in registers, so there is room for the 256-column tile of wq_b, 15 % faster here than 128 columns.
    // Blocks of exactly 12 tiles (at 8,192 columns): 10, 11 or 14 are 8 to 16 % slower on the 48 SMs.
    Args a = base_args(M, cx, 12 * tp::kOMidDim / K, 2);
    if (!map2d(a.ta, x, K, M, K, 128, 128) || !map2d(a.tb, w, K, N, w_cols, 128, 256)) return false;
    a.as = xs; a.ws = ws; a.c = o; a.N = N; a.K = K; a.a_sc_stride = K / 32; a.w_sc_stride = w_cols / 32; a.c_stride = N;
    return (out_bf16 ? launch<128, 256, 128, 2, kBf16, kPlain, 8, true>(a, cx.ctas, st)
                     : launch<128, 256, 128, 2, kF32, kPlain, 8, true>(a, cx.ctas, st)) == cudaSuccess;
}

// Same outputs as rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<false> on [M, 1280].
inline cudaError_t launch_q_norm(const __nv_bfloat16* x, const void* w, uint32_t w_dtype, uint8_t* out, uint8_t* out_sc,
    int M, float eps, cudaStream_t st) {
    norm_rows_kernel<false><<<(M + 7) / 8, 256, 0, st>>>(x, w, w_dtype, nullptr, nullptr, out, out_sc, M, eps);
    return cudaPeekAtLastError();
}
// Same outputs as rt_kv_win_norm_rope_mxfp8_emit_kernel without its BF16 copy: [M, 528].
inline cudaError_t launch_kv_norm(const __nv_bfloat16* x, const void* w, uint32_t w_dtype, const int32_t* pos, const float* freqs,
    uint8_t* out, int M, float eps, cudaStream_t st) {
    norm_rows_kernel<true><<<(M + 7) / 8, 256, 0, st>>>(x, w, w_dtype, pos, freqs, out, nullptr, M, eps);
    return cudaPeekAtLastError();
}

// q_norm and kv_norm in this form: the stage is on, enough rows, and 16-byte aligned arrays.
inline bool norms_ok(const Ctx& cx, int M, std::initializer_list<const void*> p) noexcept {
    return cx.on(kNorms) && ready(cx, M) && aligned(15, p);
}

// Call once outside graph capture.
inline void init_kernel_attributes() noexcept {
    constexpr size_t wide = sizeof(Smem<128, 256, 128, 2>), three = sizeof(Smem<128, 128, 128, 3>);
    tm::ensure_dyn_smem_attr(persist_kernel<192, 128, 128, 2, kBf16, kPlain, 12, true>, sizeof(Smem<192, 128, 128, 2>));
    tm::ensure_dyn_smem_attr(persist_kernel<128, 256, 128, 2, kBf16, kPlain, 8, true>, wide);
    tm::ensure_dyn_smem_attr(persist_kernel<128, 256, 128, 2, kQuant, kPlain, 8, true>, wide);
    tm::ensure_dyn_smem_attr(persist_kernel<128, 256, 128, 2, kF32, kPlain, 8, true>, wide);
    tm::ensure_dyn_smem_attr(persist_kernel<128, 128, 128, 3, kBf16, kFour, 8, false>, three);
    tm::ensure_dyn_smem_attr(persist_kernel<128, 128, 128, 3, kBf16, kFourA2a, 8, false>, three);
    tm::ensure_dyn_smem_attr(persist_kernel<128, 128, 128, 3, kBf16, kThree, 8, false>, three);
    tm::ensure_dyn_smem_attr(persist_kernel<128, 128, 128, 3, kBf16, kTwo, 8, false>, three);
}

}  // namespace ds41::prefill_dense_p
#endif
