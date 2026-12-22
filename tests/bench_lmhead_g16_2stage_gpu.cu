// make bench-lmhead-g16-gpu on one GB10. Falsifier and benchmark of the two-stage 4-bit group-16
// certified LM head (include/ds41_lmhead_g16.hpp) against the production INT8 certified head.
//
//   bench_lmhead_g16_2stage_gpu --head model-000NN.safetensors --hidden hidden.bf16
//     --head    safetensors file with "head.weight", BF16 [129280, 5120]
//     --hidden  raw little-endian BF16 [N, 5120]: hidden states after the final norm. Each block
//               of 16 rows holds consecutive tokens. The first 1,024 rows are used.
//   Without arguments: synthetic weights. Exactness only, because survivor counts and hence times
//   depend on the real weights and hidden states.
//
// Pipeline (CUDA graph, PDL chain, no host round trip):
//   norm      |x| per row                                         production kernel
//   stage 1   coarse plane, all rows       93.1 MB per rank       upper bounds + best tile rows
//   seeds     exact BF16 scores of the 8 best stage-1 rows        lower threshold per row of X
//   filter    upper bound >= max(own threshold, threshold of the other ranks)   production kernel
//   stage 2   residual plane of survivors  2,880 B/row            tighter upper bounds
//   exact     BF16 rows of survivors       10,240 B/row           bit-identical to the dense head
//   final     top-k by (score, smaller id)
//
// Gates. Exactness: score bits and ids equal the dense BF16 head for M = 1..16, top-1 and top-8,
// T = 0, T = 1 and mixed temperatures, thresholds of one rank and of four ranks. Speed: below
// 0.70 ms at M = 4, worst of four ranks. The four ranks' shards run one after another on this GPU,
// so the exchange of thresholds is NOT in the time: the report prints what is left for it.
// Exit code: 0 pass, 1 inexact or error, 3 exact but too slow.
#include "ds41_tp4_runtime.hpp"
#include "ds41_cert_head_tc_cuda.cuh"
#include "ds41_conc_unify.hpp"
#include "ds41_lmhead_g16.hpp"
#include "ds41_numeric_guard.hpp"
#include "ds41_pdl_fused_epilogue.cuh"

#include <cuda_fp4.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "../src/runtime/01_device_primitives.cuh"
namespace g16 = ds41::lmhead_g16;
namespace cert = ds41::cert_p17c;

// What the production head takes from runtime fragments 02 and 04. Those pull in all of prefill
// (ten minutes of compilation), hence the shipped flag defaults and the short definitions here.
inline bool env_cert_p17c_enabled() { return true; }
inline bool env_cert_hi4_low_m() { return false; }
inline int env_cert_hi4_low_m_max_m() { return 12; }
inline bool env_cert_hi4_low_m_i8_refine() { return false; }
__device__ __forceinline__ int dev_float_to_ordered_int(float f) {
    const int i = __float_as_int(f);
    return i >= 0 ? i : (i ^ 0x7FFFFFFF);
}
__device__ __forceinline__ double dev_philox_gumbel_f64(uint64_t seed, uint64_t pos, uint32_t token_id) {
    const double u = (static_cast<double>(cert::philox_bits52(seed, pos, token_id)) + 0.5) * (1.0 / 4503599627370496.0);
    return -log(-log(u));
}
// Named by the dense argmax template, which is not instantiated here. Without the pruning.
[[maybe_unused]] __device__ __forceinline__ void dev_philox_gumbel_f64_update_warp_pruned(
    bool active, uint64_t seed, uint64_t pos, uint32_t token_id, float logit, double inv_t, float, double, float, int*,
    double& best_s, int32_t& best_id
) {
    if (!active || !isfinite(logit)) return;
    const double s = fma(static_cast<double>(logit), inv_t, dev_philox_gumbel_f64(seed, pos, token_id));
    if (s > best_s || (s == best_s && static_cast<int32_t>(token_id) < best_id)) { best_s = s; best_id = static_cast<int32_t>(token_id); }
}
#include "../src/runtime/16_lm_head.cuh"

using g16::kSeeds;

#define CUDA(call) do { const cudaError_t ec = (call); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(ec)); \
    std::exit(1); } } while (0)

constexpr int K = g16::kHidden, kVocab = 129280, kRanks = 4, V = kVocab / kRanks;
constexpr int kXRow = K / 8;              // uint4 per BF16 row
constexpr int kMaxWarps = 24;             // per CTA of a scan
constexpr double kNone = -1e300;          // "no score", as in the production head
constexpr float kGateMs = 0.70f;
static_assert(V % g16::kTileRows == 0 && K == kHiddenSize);

// ===================================================================================== kernels
struct Rows { // sampling inputs of the M rows of X
    const float* x_norms;
    const uint64_t* seeds;
    const uint64_t* pos;
    const float* temps;
    int vocab_off;
};

struct Row {
    uint64_t seed, pos;
    double inv_t;
    float xn, inv_rd, inv_ru;
    bool greedy;

    __device__ __forceinline__ Row(const Rows& r, int m) {
        const float temp = r.temps[m];
        greedy = !isfinite(temp) || temp <= 0.0f;
        inv_t  = greedy ? 1.0 : 1.0 / static_cast<double>(temp);
        inv_rd = greedy ? 1.0f : fmaxf(0.0f, __double2float_rd(inv_t));
        inv_ru = greedy ? 1.0f : __double2float_ru(inv_t);
        seed   = r.seeds[m];
        pos    = r.pos[m];
        xn     = r.x_norms[m];
    }
    __device__ __forceinline__ void bounds(float y, float bound, int gid, float& lb, float& ub, float& mid) const {
        float glb = 0.0f, gub = 0.0f;
        if (!greedy) cert::gumbel_bounds_from_bits52(cert::philox_bits52(seed, pos, static_cast<uint32_t>(gid)), glb, gub);
        cert::certified_score_bounds_f32(y, bound, xn, greedy, inv_rd, inv_ru, glb, gub, lb, ub, mid);
    }
    // Same expression as in the production argmax and rescore kernels.
    __device__ __forceinline__ double score(float y, int gid) const {
        if (!isfinite(y)) return ds41::numeric_guard::fault_score();
        const double l = static_cast<double>(y);
        return greedy ? l : fma(l, inv_t, dev_philox_gumbel_f64(seed, pos, static_cast<uint32_t>(gid)));
    }
};

// ---------------------------------------------------------------------------------- 4-bit scans
struct Chunk { uint4 scale, nib[2]; }; // one lane's share of 256 columns x 8 rows

struct CoarsePlane { // group = tile of 8 consecutive vocabulary rows
    const uint8_t* plane;
    const uint8_t* base = nullptr;
    __device__ __forceinline__ void open(int group, int) { base = plane + static_cast<size_t>(group) * g16::kTileBytes; }
    __device__ __forceinline__ void load(Chunk& q, int s, int c, int t, uint64_t pol) const {
        q.scale  = prim::ld_u4_pol(reinterpret_cast<const uint4*>(base + g16::tile_scale_offset(c, s)), pol);
        q.nib[0] = prim::ld_u4_pol(reinterpret_cast<const uint4*>(base + g16::tile_nibble_offset(c, s, 0, t)), pol);
        q.nib[1] = prim::ld_u4_pol(reinterpret_cast<const uint4*>(base + g16::tile_nibble_offset(c, s, 1, t)), pol);
    }
};

struct ResidualPlane { // group = 8 consecutive survivors
    const uint8_t* plane;
    const int32_t* ids;
    int n;
    const uint8_t* base = nullptr;
    __device__ __forceinline__ void open(int group, int c) {
        base = plane + static_cast<size_t>(ids[min(group * 8 + c, n - 1)]) * g16::kRowBytes;
    }
    __device__ __forceinline__ void load(Chunk& q, int s, int, int t, uint64_t pol) const {
        q.scale  = prim::ld_u4_pol(reinterpret_cast<const uint4*>(base + g16::row_scale_offset(s)), pol);
        q.nib[0] = prim::ld_u4_pol(reinterpret_cast<const uint4*>(base + g16::row_nibble_offset(s, 0, t)), pol);
        q.nib[1] = prim::ld_u4_pol(reinterpret_cast<const uint4*>(base + g16::row_nibble_offset(s, 1, t)), pol);
    }
};

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
    const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), *reinterpret_cast<const __nv_bfloat162*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// 16 k16 steps of one warp: 8 or 16 rows of X times 8 columns of W.
template <int MT>
__device__ __forceinline__ void mma_chunk(const Chunk& q, const uint32_t* xf, float (&d)[4]) {
    constexpr int WORDS = MT / 4;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint4 n = q.nib[w >> 2];
        const uint32_t word = (w & 3) == 0 ? n.x : (w & 3) == 1 ? n.y : (w & 3) == 2 ? n.z : n.w;
        const uint32_t sc = (w >> 1) == 0 ? q.scale.x : (w >> 1) == 1 ? q.scale.y : (w >> 1) == 2 ? q.scale.z : q.scale.w;
        uint32_t p[4];
        g16::unpack_word(word, p[0], p[1], p[2], p[3]);
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int step = 2 * w + e;
            const uint32_t s = g16::scale_bf16x2((sc >> (8 * (step & 3))) & 0xFFu);
            const uint32_t b0 = mul_bf16x2(p[2 * e], s), b1 = mul_bf16x2(p[2 * e + 1], s);
            const uint32_t* x = xf + step * 32 * WORDS;
            if constexpr (WORDS == 2) {
                const uint2 a = *reinterpret_cast<const uint2*>(x);
                dspark_int8::mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], a.x, 0u, a.y, 0u, b0, b1);
            } else {
                const uint4 a = *reinterpret_cast<const uint4*>(x);
                dspark_int8::mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], a.x, a.y, a.z, a.w, b0, b1);
            }
        }
    }
}

// Every warp streams its own groups of 8 rows with DEPTH chunks in flight. One CTA fills an SM, X
// stays in shared memory as MMA fragments: all of K for M <= 8, one half at a time for M <= 16.
// Calls emit(group, d) with the 16 x 8 products of each group (this lane's four of them).
template <int MT, int DEPTH, bool WAIT, class Plane, class Emit>
__device__ __forceinline__ void scan_groups(Plane plane, const uint4* X, int M, int groups, Emit emit) {
    constexpr int WORDS = MT / 4, PARTS = MT / 8, CHUNKS = g16::kSupers / PARTS;
    static_assert((MT == 8 || MT == 16) && CHUNKS % DEPTH == 0);
    extern __shared__ __align__(16) uint32_t xf[]; // [CHUNKS * 16][32][WORDS]
    const int tid = threadIdx.x, lane = tid & 31, c = lane >> 2, t = lane & 3, threads = blockDim.x;
    const int stride = (threads >> 5) * gridDim.x;
    const uint64_t pol = prim::evict_first_pol();

    int group = (tid >> 5) * gridDim.x + blockIdx.x;
    int next = group, next_s = 0; // position of the next load
    Chunk q[DEPTH];
    if (next < groups) plane.open(next, c);
    auto fetch = [&](Chunk& slot) {
        if (next < groups) plane.load(slot, next_s, c, t, pol);
        if (++next_s == g16::kSupers) {
            next_s = 0;
            next += stride;
            if (next < groups) plane.open(next, c);
        }
    };
    #pragma unroll
    for (int i = 0; i < DEPTH; ++i) fetch(q[i]);
    prim::pdl_wait<WAIT>(); // the weights are static: their first loads overlap the previous kernel

    auto load_x = [&](int part) {
        constexpr int PER_ROW = kXRow / PARTS;
        const int n = M * PER_ROW;
        for (int i = tid; i < n; i += 4 * threads) {
            uint4 v[4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int j = i + b * threads;
                if (j < n) v[b] = __ldg(X + (j / PER_ROW) * kXRow + part * PER_ROW + j % PER_ROW);
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int j = i + b * threads;
                if (j >= n) break;
                uint32_t* dst = xf + g16::xfrag_index(WORDS, j / PER_ROW, (j % PER_ROW) >> 1, j & 1, 0);
                dst[0] = v[b].x; dst[WORDS] = v[b].y; dst[2 * WORDS] = v[b].z; dst[3 * WORDS] = v[b].w;
            }
        }
    };
    load_x(0);
    __syncthreads();

    const int rounds = (groups + stride - 1) / stride;
    for (int r = 0; r < rounds; ++r, group += stride) {
        const bool active = group < groups;
        if constexpr (PARTS == 1) { if (!active) break; }
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int part = 0; part < PARTS; ++part) {
            if constexpr (PARTS > 1) {
                if (r + part > 0) { __syncthreads(); load_x(part); __syncthreads(); }
            }
            if (!active) continue;
            for (int s = 0; s < CHUNKS; s += DEPTH) {
                #pragma unroll
                for (int i = 0; i < DEPTH; ++i) {
                    mma_chunk<MT>(q[i], xf + ((s + i) * 16 * 32 + lane) * WORDS, d);
                    fetch(q[i]);
                }
            }
        }
        if (active) emit(group, d);
    }
}

// Rows of X without data (m >= M) leave garbage in their own rows of the product only.
template <int MT, int WARPS, int DEPTH>
__global__ __launch_bounds__(WARPS * 32, 1) void g16_stage1_kernel(
    const uint4* __restrict__ X, const uint8_t* __restrict__ coarse, const float* __restrict__ bound1, Rows rows,
    float* __restrict__ y1, float* __restrict__ ub1, uint64_t* __restrict__ cand, int M
) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    uint64_t best[MT / 8] = {};
    scan_groups<MT, DEPTH, true>(CoarsePlane{coarse}, X, M, V / g16::kTileRows, [&](int tile, const float (&d)[4]) {
        #pragma unroll
        for (int h = 0; h < MT / 8; ++h) {
            const int m = g + 8 * h;
            if (m >= M) continue;
            const Row row(rows, m);
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int v = tile * g16::kTileRows + 2 * t + e;
                float lb, ub, mid;
                row.bounds(d[2 * h + e], bound1[v], rows.vocab_off + v, lb, ub, mid);
                y1[m * V + v]  = d[2 * h + e];
                ub1[m * V + v] = ub;
                const uint64_t key = (static_cast<uint64_t>(cert::cuda::p17c_f32_to_ordered_u32(mid)) << 32) | static_cast<uint32_t>(v);
                best[h] = max(best[h], key);
            }
        }
    });
    const int warp = (threadIdx.x >> 5) * gridDim.x + blockIdx.x, warps = WARPS * gridDim.x;
    #pragma unroll
    for (int h = 0; h < MT / 8; ++h) {
        best[h] = max(best[h], __shfl_xor_sync(0xFFFFFFFFu, best[h], 1));
        best[h] = max(best[h], __shfl_xor_sync(0xFFFFFFFFu, best[h], 2));
        if (t == 0 && g + 8 * h < M) cand[(g + 8 * h) * warps + warp] = best[h];
    }
    prim::pdl_launch_dependents<true>();
}

template <int MT>
__global__ __launch_bounds__(512, 1) void g16_stage2_kernel(
    const uint4* __restrict__ X, const uint8_t* __restrict__ residual, const float* __restrict__ bound2, Rows rows,
    const float* __restrict__ y1, const unsigned long long* __restrict__ best_lb,
    const int32_t* __restrict__ ids1, const int32_t* __restrict__ masks1, int32_t* __restrict__ n_surv,
    int32_t* __restrict__ ids2, int32_t* __restrict__ masks2, float* __restrict__ y2_out, int M
) {
    prim::pdl_wait<true>();
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, n = n_surv[0];
    scan_groups<MT, 2, false>(ResidualPlane{residual, ids1, n}, X, M, (n + 7) / 8, [&](int group, const float (&d)[4]) {
        uint32_t keep = 0u; // rows of X that still need column 2t (low half) and 2t+1 (high half)
        #pragma unroll
        for (int h = 0; h < MT / 8; ++h) {
            const int m = g + 8 * h;
            if (m >= M) continue;
            const Row row(rows, m);
            const float threshold = __double2float_rd(cert::cuda::p17c_ordered_u64_to_f64(best_lb[m]));
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int i = group * 8 + 2 * t + e;
                if (i >= n || ((masks1[i] >> m) & 1) == 0) continue;
                const int v = ids1[i];
                const float y = y1[m * V + v] + d[2 * h + e];
                float lb, ub, mid;
                row.bounds(y, bound2[v], rows.vocab_off + v, lb, ub, mid);
                if (ub >= threshold) keep |= 1u << (m + 16 * e);
                if (y2_out) y2_out[m * V + v] = y;
            }
        }
        #pragma unroll
        for (int off = 4; off < 32; off <<= 1) keep |= __shfl_xor_sync(0xFFFFFFFFu, keep, off);
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint32_t mask = (keep >> (16 * e)) & 0xFFFFu;
            if (g != 0 || mask == 0u) continue;
            const int slot = atomicAdd(n_surv + 1, 1);
            ids2[slot]   = ids1[group * 8 + 2 * t + e];
            masks2[slot] = static_cast<int32_t>(mask);
        }
    });
    prim::pdl_launch_dependents<true>();
}

// ---------------------------------------------------------------------- selection and exact rows
struct Cand { double s; int32_t id; };
__host__ __device__ __forceinline__ bool better(const Cand& a, const Cand& b) {
    return a.s > b.s || (a.s == b.s && a.id < b.id);
}

struct ExactSmem {
    uint4    w[80][2][8];     // [k16 step][half][column]
    uint32_t x[80][32][4];    // MMA fragments of X
    double   score[kSeeds];
    int32_t  id[8];           // rows of the head, < 0: none
    uint32_t mask[8];
    Cand     best[8];
};
static_assert(sizeof(ExactSmem) <= 99 * 1024);

// Best candidate after `last`, 256 threads. {kNone, INT_MAX} if there is none.
template <class Load>
__device__ __forceinline__ Cand next_best(Load load, int n, Cand last, Cand* sm) {
    const int tid = threadIdx.x, lane = tid & 31;
    Cand best{kNone, INT_MAX};
    for (int i = tid; i < n; i += 256) {
        const Cand c = load(i);
        if (c.s > kNone && better(last, c) && better(c, best)) best = c;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const Cand o{__shfl_xor_sync(0xFFFFFFFFu, best.s, off), __shfl_xor_sync(0xFFFFFFFFu, best.id, off)};
        if (better(o, best)) best = o;
    }
    if (lane == 0) sm[tid >> 5] = best;
    __syncthreads();
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (better(sm[w], best)) best = sm[w];
    __syncthreads();
    return best;
}

// Exact products of M <= 16 rows of X and the 8 rows sm.id of the BF16 head, 256 threads. The k16
// steps run in ascending order from zero in one warp, exactly like the dense tensor-core head, so
// the FP32 results have the same bits. The other warps only move data: 1,280 columns ahead.
// The four products of a lane of warp 0 are rows g, g+8 and columns 2t, 2t+1.
__device__ __forceinline__ void exact_rows(const uint4* X, int M, const uint4* head, ExactSmem& sm, float (&d)[4]) {
    constexpr int PER_ROW = 160, WQ = 8 * PER_ROW / 256, XQ = 16 * PER_ROW / 256;
    const int tid = threadIdx.x;
    const uint64_t pol = prim::evict_first_pol();
    uint4 w[WQ], x[XQ];
    auto fetch = [&](int part) {
        #pragma unroll
        for (int q = 0; q < WQ; ++q) {
            const int i = q * 256 + tid, id = sm.id[i / PER_ROW];
            w[q] = id < 0 ? make_uint4(0u, 0u, 0u, 0u)
                          : prim::ld_u4_pol(head + static_cast<size_t>(id) * kXRow + part * PER_ROW + i % PER_ROW, pol);
        }
        #pragma unroll
        for (int q = 0; q < XQ; ++q) {
            const int i = q * 256 + tid, m = i / PER_ROW;
            if (m < M) x[q] = __ldg(X + m * kXRow + part * PER_ROW + i % PER_ROW);
        }
    };
    fetch(0);
    d[0] = d[1] = d[2] = d[3] = 0.0f;
    for (int part = 0; part < 4; ++part) {
        #pragma unroll
        for (int q = 0; q < WQ; ++q) {
            const int i = q * 256 + tid, r = i % PER_ROW;
            sm.w[r >> 1][r & 1][i / PER_ROW] = w[q];
        }
        #pragma unroll
        for (int q = 0; q < XQ; ++q) {
            const int i = q * 256 + tid, r = i % PER_ROW, m = i / PER_ROW;
            if (m >= M) continue;
            uint32_t* dst = &sm.x[0][0][0] + g16::xfrag_index(4, m, r >> 1, r & 1, 0);
            dst[0] = x[q].x; dst[4] = x[q].y; dst[8] = x[q].z; dst[12] = x[q].w;
        }
        if (part < 3) fetch(part + 1);
        __syncthreads();
        if (tid < 32) {
            for (int s = 0; s < 80; ++s) {
                const uint4 a = *reinterpret_cast<const uint4*>(sm.x[s][tid]);
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(sm.w[s][0])[tid];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(sm.w[s][1])[tid];
                dspark_int8::mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], a.x, a.y, a.z, a.w, b0, b1);
            }
        }
        __syncthreads();
    }
}

// One CTA per row of X. The k-th best of these exact scores is a lower bound of the k-th best score.
// topk = 0 leaves the threshold open, so that every row passes both stages (audit).
__global__ __launch_bounds__(256) void g16_seed_kernel(
    const uint4* __restrict__ X, const uint4* __restrict__ head, Rows rows, const uint64_t* __restrict__ cand, int n_cand,
    const double* __restrict__ remote, double* __restrict__ seed_scores, unsigned long long* __restrict__ best_lb, int topk
) {
    extern __shared__ ExactSmem smem[];
    ExactSmem& sm = smem[0];
    prim::pdl_wait<true>();
    const int m = blockIdx.x, tid = threadIdx.x;
    Cand last{CUDART_INF, -1};
    for (int i = 0; i < kSeeds; ++i) {
        last = next_best([&](int j) {
            const uint64_t key = cand[static_cast<size_t>(m) * n_cand + j];
            return key == 0u ? Cand{kNone, INT_MAX}
                             : Cand{static_cast<double>(static_cast<uint32_t>(key >> 32)), static_cast<int32_t>(key)};
        }, n_cand, last, sm.best);
        if (tid == 0) sm.id[i] = last.s > kNone ? last.id : -1;
    }
    __syncthreads();
    float d[4];
    exact_rows(X + m * kXRow, 1, head, sm, d);
    if (tid < 4) {
        const Row row(rows, m);
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int id = sm.id[2 * tid + e];
            sm.score[2 * tid + e] = (id < 0 || !isfinite(d[e])) ? kNone : row.score(d[e], rows.vocab_off + id);
        }
    }
    __syncthreads();
    if (tid == 0) {
        for (int i = 1; i < kSeeds; ++i) {
            for (int j = i; j > 0 && sm.score[j] > sm.score[j - 1]; --j) {
                const double s = sm.score[j];
                sm.score[j] = sm.score[j - 1];
                sm.score[j - 1] = s;
            }
        }
        for (int i = 0; i < kSeeds; ++i) seed_scores[m * kSeeds + i] = sm.score[i];
        best_lb[m] = cert::cuda::p17c_f64_to_ordered_u64(fmax(topk > 0 ? sm.score[topk - 1] : kNone, remote[m]));
    }
    prim::pdl_launch_dependents<true>();
}

__global__ __launch_bounds__(256) void g16_exact_kernel(
    const uint4* __restrict__ X, const uint4* __restrict__ head, Rows rows, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ masks, const int32_t* __restrict__ n_surv, double* __restrict__ scores, int M
) {
    extern __shared__ ExactSmem smem[];
    ExactSmem& sm = smem[0];
    prim::pdl_wait<true>();
    const int tid = threadIdx.x, n = *n_surv, g = tid >> 2, t = tid & 3;
    for (int first = blockIdx.x * 8; first < n; first += gridDim.x * 8) {
        if (tid < 8) {
            sm.id[tid]   = first + tid < n ? ids[first + tid] : -1;
            sm.mask[tid] = first + tid < n ? static_cast<uint32_t>(masks[first + tid]) : 0u;
        }
        __syncthreads();
        float d[4];
        exact_rows(X, M, head, sm, d);
        if (tid < 32) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = g + 8 * h;
                if (m >= M) continue;
                const Row row(rows, m);
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int c = 2 * t + e;
                    if (sm.id[c] < 0) continue;
                    scores[static_cast<size_t>(first + c) * 16 + m] =
                        ((sm.mask[c] >> m) & 1u) != 0u ? row.score(d[2 * h + e], rows.vocab_off + sm.id[c]) : kNone;
                }
            }
        }
        __syncthreads();
    }
    prim::pdl_launch_dependents<true>();
}

template <class Load>
__device__ __forceinline__ void write_topk(Load load, int n, int topk, int vocab_off, bool ok, double* out_s, int32_t* out_id, Cand* sm) {
    Cand last{CUDART_INF, -1};
    for (int i = 0; i < topk; ++i) {
        last = next_best(load, n, last, sm);
        if (threadIdx.x == 0) {
            out_s[i]  = ok ? last.s : ds41::numeric_guard::fault_score();
            out_id[i] = last.s > kNone ? last.id : vocab_off;
        }
    }
}

__global__ __launch_bounds__(256) void g16_final_kernel(
    const double* __restrict__ scores, const int32_t* __restrict__ ids, const int32_t* __restrict__ n_surv, Rows rows,
    double* __restrict__ out_s, int32_t* __restrict__ out_id, int topk
) {
    __shared__ Cand sm[8];
    prim::pdl_wait<true>();
    const int m = blockIdx.x;
    write_topk([&](int i) { return Cand{scores[static_cast<size_t>(i) * 16 + m], rows.vocab_off + ids[i]}; },
               *n_surv, topk, rows.vocab_off, ds41::numeric_guard::row_norm_ok(rows.x_norms[m]),
               out_s + m * kSeeds, out_id + m * kSeeds, sm);
}

// Reference: the dense BF16 head. One accumulator per logit, k16 steps in ascending order from zero,
// as in rt_linear_bf16_tc_decode_kernel; no staging, nothing shared with the kernels above.
__global__ void dense_kernel(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ head, float* __restrict__ logits) {
    const int tid = threadIdx.x, g = (tid & 31) >> 2, t = tid & 3, tile = blockIdx.x * (blockDim.x / 32) + (tid >> 5);
    if (tile >= V / 8) return;
    const __nv_bfloat16 *x0 = X + g * K + 2 * t, *x1 = x0 + 8 * K, *w = head + static_cast<size_t>(tile * 8 + g) * K + 2 * t;
    const auto pair = [](const __nv_bfloat16* p) { return __ldg(reinterpret_cast<const uint32_t*>(p)); };
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < K; k += 16) {
        dspark_int8::mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], pair(x0 + k), pair(x1 + k), pair(x0 + k + 8), pair(x1 + k + 8),
                                       pair(w + k), pair(w + k + 8));
    }
    for (int i = 0; i < 4; ++i) logits[static_cast<size_t>(g + 8 * (i >> 1)) * V + tile * 8 + 2 * t + (i & 1)] = d[i];
}
__global__ void dense_topk_kernel(const float* __restrict__ logits, Rows rows, double* __restrict__ out_s, int32_t* __restrict__ out_id) {
    __shared__ Cand sm[8];
    const int m = blockIdx.x;
    const Row row(rows, m);
    write_topk([&](int v) { return Cand{row.score(logits[static_cast<size_t>(m) * V + v], rows.vocab_off + v), rows.vocab_off + v}; },
               V, kSeeds, rows.vocab_off, true, out_s + m * kSeeds, out_id + m * kSeeds, sm);
}

// -------------------------------------------------------------------------------------- encoder
// One thread per 32 columns, so no two threads write the same word.
__global__ void g16_build_kernel(
    const __nv_bfloat16* __restrict__ head, uint8_t* __restrict__ coarse, uint8_t* __restrict__ residual,
    float* __restrict__ bound1, float* __restrict__ bound2
) {
    __shared__ double sm[g16::kBlocks][3];
    const int v = blockIdx.x, b = threadIdx.x, s = b >> 3, j = (b >> 2) & 1, word = b & 3, c = v & 7;
    float w[32], r1[32], r2[32];
    for (int i = 0; i < 32; ++i) w[i] = __bfloat162float(head[static_cast<size_t>(v) * K + b * 32 + i]);
    const g16::BlockCode c1 = g16::encode_block(w, r1), c2 = g16::encode_block(r1, r2);
    uint8_t* tile = coarse + static_cast<size_t>(v >> 3) * g16::kTileBytes;
    uint8_t* row  = residual + static_cast<size_t>(v) * g16::kRowBytes;
    for (int t = 0; t < 4; ++t) {
        reinterpret_cast<uint32_t*>(tile + g16::tile_nibble_offset(c, s, j, t))[word] = c1.words[t];
        reinterpret_cast<uint32_t*>(row + g16::row_nibble_offset(s, j, t))[word] = c2.words[t];
    }
    for (int g = 0; g < 2; ++g) {
        tile[g16::tile_scale_offset(c, s) + (b & 7) * 2 + g] = c1.scale[g];
        row[g16::row_scale_offset(s) + (b & 7) * 2 + g] = c2.scale[g];
    }
    double sum[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < 32; ++i) {
        sum[0] += static_cast<double>(w[i]) * w[i];
        sum[1] += static_cast<double>(r1[i]) * r1[i];
        sum[2] += static_cast<double>(r2[i]) * r2[i];
    }
    for (int i = 0; i < 3; ++i) sm[b][i] = sum[i];
    __syncthreads();
    if (b == 0) {
        for (int k = 1; k < g16::kBlocks; ++k) for (int i = 0; i < 3; ++i) sum[i] += sm[k][i];
        const double wn = sqrt(sum[0]), n1 = sqrt(sum[1]), n2 = sqrt(sum[2]);
        const bool ok = isfinite(wn) && isfinite(n1) && isfinite(n2); // else the row always survives
        bound1[v] = ok ? g16::row_bound1(wn, n1) : CUDART_INF_F;
        bound2[v] = ok ? g16::row_bound2(wn, n1, n2) : CUDART_INF_F;
    }
}

// -------------------------------------------------------------------- synthetic data and harness
__device__ float noise(uint64_t stream, uint64_t a, uint32_t b) { // unit variance, sum of four uniforms
    const uint64_t u = cert::philox_bits52(stream, a, b);
    const int sum = static_cast<int>(u & 8191u) + static_cast<int>((u >> 13) & 8191u) +
                    static_cast<int>((u >> 26) & 8191u) + static_cast<int>((u >> 39) & 8191u);
    return (static_cast<float>(sum) / 8192.0f - 2.0f) * 1.7320508f;
}
__device__ float synth_weight(int gid, int k) { // row 40000 (rank 1) repeats row 7 (rank 0): exact ties
    return __bfloat162float(__float2bfloat16_rn(0.01f * noise(1u, gid == 40000 ? 7u : static_cast<uint64_t>(gid), k)));
}
__global__ void synth_head_kernel(__nv_bfloat16* head, int vocab_off) {
    const int v = blockIdx.x;
    for (int k = threadIdx.x; k < K; k += blockDim.x) head[static_cast<size_t>(v) * K + k] = __float2bfloat16_rn(synth_weight(vocab_off + v, k));
}
__global__ void synth_hidden_kernel(__nv_bfloat16* x) {
    const int n = blockIdx.x;
    const int a = n % 16 == 0 ? 7 : static_cast<int>(cert::philox_bits52(2u, n, 0u) % kVocab);
    const int b = static_cast<int>(cert::philox_bits52(2u, n, 1u) % kVocab);
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        x[static_cast<size_t>(n) * K + k] = __float2bfloat16_rn(20.0f * synth_weight(a, k) + 18.0f * synth_weight(b, k) + noise(3u, n, k));
    }
}

struct Batch { // fixed addresses, because the CUDA graphs are captured once
    __nv_bfloat16* x;
    uint64_t *seeds, *pos;
    float* temps;
    double* remote;
};
__global__ void load_batch_kernel(const uint4* x, const uint64_t* seeds, const uint64_t* pos, const float* temps, const double* remote, Batch b) {
    const int m = blockIdx.x, i = threadIdx.x; // 640 threads
    reinterpret_cast<uint4*>(b.x)[m * kXRow + i] = x[m * kXRow + i];
    if (i == 0) {
        b.seeds[m] = seeds[m];
        b.pos[m] = pos[m];
        b.temps[m] = temps[m];
        b.remote[m] = remote ? remote[m] : kNone;
    }
}
// Reads 64 MiB: the L2 then holds clean lines of something else, as after the decoder layers.
constexpr int kFlushU4 = 4 << 20;
__global__ void flush_l2_kernel(uint4* buf) {
    uint32_t sum = 0u;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kFlushU4; i += gridDim.x * blockDim.x) sum += buf[i].x;
    if (sum == 0xFFFFFFFFu) buf[0].x = sum;
}

// ======================================================================================== host
cudaStream_t S;
int g_sms = 48;

template <class T> T* dev(size_t n) {
    void* p = nullptr;
    CUDA(cudaMalloc(&p, n * sizeof(T)));
    CUDA(cudaMemset(p, 0, n * sizeof(T)));
    return static_cast<T*>(p);
}
template <class T> T* upload(const std::vector<T>& v) {
    T* p = dev<T>(v.size());
    CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> std::vector<T> download(const T* p, size_t n) {
    std::vector<T> v(n);
    CUDA(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
void sync() { CUDA(cudaStreamSynchronize(S)); }
void fail(const std::string& what) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    std::exit(1);
}
bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }
double quantile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    return v[static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5)];
}

struct Shard {
    __nv_bfloat16* head;
    uint8_t *coarse, *residual;
    float *bound1, *bound2;
    int8_t* w8;
    float *scale8, *wnorm8, *bound8;
    int off;

    void build() const {
        g16_build_kernel<<<V, g16::kBlocks, 0, S>>>(head, coarse, residual, bound1, bound2);
        rt_cert_int8_build_kernel<<<V, 256, 0, S>>>(head, w8, scale8, wnorm8, bound8, V, K);
        CUDA(cudaPeekAtLastError());
        sync();
    }
    CertInt8HeadView int8_view() const {
        CertInt8HeadView h;
        h.w_int8 = w8; h.row_scale = scale8; h.row_wnorm = wnorm8; h.row_bound = bound8;
        h.vocab_local = V; h.vocab_offset = off; h.hidden_size = K;
        return h;
    }
};
Shard make_shard(int rank) {
    const size_t n = V;
    return {dev<__nv_bfloat16>(n * K), dev<uint8_t>(n * g16::kRowBytes), dev<uint8_t>(n * g16::kRowBytes), dev<float>(n), dev<float>(n),
            dev<int8_t>(n * K), dev<float>(n), dev<float>(n), dev<float>(n), rank * V};
}

struct Work {
    Batch in{dev<__nv_bfloat16>(16 * K), dev<uint64_t>(16), dev<uint64_t>(16), dev<float>(16), dev<double>(16)};
    float* x_norms = dev<float>(16);
    unsigned long long *best_lb = dev<unsigned long long>(16), *seed_v = dev<unsigned long long>(16);
    int32_t* n_surv = dev<int32_t>(16);
    float *y1 = dev<float>(16 * V), *ub1 = dev<float>(16 * V);
    uint64_t* cand = nullptr;
    double* seed_scores = dev<double>(16 * kSeeds);
    int32_t *ids1 = dev<int32_t>(4 * V), *masks1 = ids1 + V; // 4 V: scratch size of the production head
    int32_t *ids2 = dev<int32_t>(V), *masks2 = dev<int32_t>(V);
    double* scores = dev<double>(16 * static_cast<size_t>(V));
    double* out_s = dev<double>(16 * kSeeds);
    int32_t* out_id = dev<int32_t>(16 * kSeeds);
    double* coarse8 = dev<double>(16 * static_cast<size_t>(V));
    double* arg_s = dev<double>(16);
    int32_t* arg_id = dev<int32_t>(16);
    float* logits = dev<float>(16 * V);
    uint4* flush = dev<uint4>(kFlushU4);

    Work() { cand = dev<uint64_t>(static_cast<size_t>(16) * g_sms * kMaxWarps); }
    Rows rows(const Shard& s) const { return {x_norms, in.seeds, in.pos, in.temps, s.off}; }
    const uint4* x() const { return reinterpret_cast<const uint4*>(in.x); }
};

template <class... E, class... A> void pdl(int grid, int threads, size_t smem, void (*kernel)(E...), A&&... args) {
    CUDA(pdl_epilogue::launch_pdl_kernel<true>(dim3(grid), dim3(threads), smem, S, kernel, std::forward<A>(args)...));
}

using Stage1 = void (*)(const uint4*, const uint8_t*, const float*, Rows, float*, float*, uint64_t*, int);
struct Variant { const char* name; int warps; Stage1 m8, m16; };
const Variant kVariants[] = {
    {"16 warps, 2 chunks in flight", 16, g16_stage1_kernel<8, 16, 2>, g16_stage1_kernel<16, 16, 2>},
    {"24 warps, 2 chunks in flight", 24, g16_stage1_kernel<8, 24, 2>, g16_stage1_kernel<16, 24, 2>},
    {" 8 warps, 5 chunks in flight", 8, g16_stage1_kernel<8, 8, 5>, g16_stage1_kernel<16, 8, 5>},
};
int g_variant8 = 0, g_variant16 = 0;
constexpr size_t kXSmem = static_cast<size_t>(K) * 8 * 2; // 80 KB

enum Upto { kStage1, kSeed, kStage2, kAll };
void launch_exact(const Work& w, const Shard& s, int M, int topk, const int32_t* ids, const int32_t* masks, const int32_t* n) {
    pdl(g_sms, 256, sizeof(ExactSmem), g16_exact_kernel, w.x(), reinterpret_cast<const uint4*>(s.head), w.rows(s), ids, masks, n, w.scores, M);
    if (topk > 0) pdl(M, 256, 0, g16_final_kernel, w.scores, ids, n, w.rows(s), w.out_s, w.out_id, topk);
}
void launch_g16(const Work& w, const Shard& s, int M, int topk, Upto upto = kAll, float* y2_out = nullptr) {
    const Variant& var = kVariants[M <= 8 ? g_variant8 : g_variant16];
    pdl(M, 256, 0, rt_cert_int8_xnorm_init_kernel<true>, w.in.x, w.x_norms, w.best_lb, w.seed_v, w.n_surv, M, K);
    pdl(g_sms, var.warps * 32, kXSmem, M <= 8 ? var.m8 : var.m16, w.x(), s.coarse, s.bound1, w.rows(s), w.y1, w.ub1, w.cand, M);
    if (upto == kStage1) return;
    pdl(M, 256, sizeof(ExactSmem), g16_seed_kernel, w.x(), reinterpret_cast<const uint4*>(s.head), w.rows(s), w.cand, g_sms * var.warps,
        w.in.remote, w.seed_scores, w.best_lb, topk);
    if (upto == kSeed) return;
    pdl((V + 255) / 256, 256, 0, cert::cuda::p17c_cert_filter_f32_m16_kernel<true>, w.ub1, w.best_lb, w.ids1, w.masks1, w.n_surv, M, V, V);
    pdl(g_sms, 512, kXSmem, M <= 8 ? g16_stage2_kernel<8> : g16_stage2_kernel<16>, w.x(), s.residual, s.bound2, w.rows(s), w.y1, w.best_lb,
        w.ids1, w.masks1, w.n_surv, w.ids2, w.masks2, y2_out, M);
    if (upto == kStage2) return;
    launch_exact(w, s, M, topk, w.ids2, w.masks2, w.n_surv + 1);
}
void launch_int8_pass1(const Work& w, const Shard& s, int M) {
    CUDA(launch_rt_cert_int8_lmhead_pass1(w.in.x, s.int8_view(), w.x_norms, w.in.seeds, w.in.pos, w.in.temps, w.coarse8, w.best_lb,
                                          w.seed_v, w.n_surv, M, V, K, s.off, S));
}
void launch_int8(const Work& w, const Shard& s, int M) { // production
    launch_int8_pass1(w, s, M);
    CUDA(launch_rt_cert_int8_lmhead_rescore(w.in.x, s.head, s.int8_view(), w.x_norms, w.seed_v, w.in.seeds, w.in.pos, w.in.temps, w.coarse8,
                                            w.best_lb, w.ids1, w.n_surv, w.arg_s, w.arg_id, M, V, K, s.off, S));
}
void launch_int8_new_exact(const Work& w, const Shard& s, int M) { // production screen, exact stage of this file
    launch_int8_pass1(w, s, M);
    const float* ub = reinterpret_cast<const float*>(w.coarse8) + (M <= 8 ? static_cast<size_t>(M) * V : 0u);
    pdl((V + 255) / 256, 256, 0, cert::cuda::p17c_cert_filter_f32_m16_kernel<true>, ub, w.best_lb, w.ids1, w.masks1, w.n_surv, M, V, V);
    launch_exact(w, s, M, 1, w.ids1, w.masks1, w.n_surv);
}

struct Graph {
    cudaGraph_t g{};
    cudaGraphExec_t exec{};
    explicit Graph(const std::function<void()>& launch) {
        CUDA(cudaStreamBeginCapture(S, cudaStreamCaptureModeGlobal));
        launch();
        CUDA(cudaStreamEndCapture(S, &g));
        CUDA(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph() { CUDA(cudaGraphExecDestroy(exec)); CUDA(cudaGraphDestroy(g)); }
};

struct TopK { std::array<Cand, kSeeds> c; };
bool same(const TopK& a, const TopK& b, int k) {
    for (int i = 0; i < k; ++i) if (!same_bits(a.c[i].s, b.c[i].s) || a.c[i].id != b.c[i].id) return false;
    return true;
}
TopK merge(const TopK* t) { // over the four ranks
    std::vector<Cand> all;
    for (int r = 0; r < kRanks; ++r) all.insert(all.end(), t[r].c.begin(), t[r].c.end());
    std::sort(all.begin(), all.end(), better);
    TopK out;
    std::copy_n(all.begin(), kSeeds, out.c.begin());
    return out;
}

constexpr const char* kTempNames[3] = {"T=0", "T=1", "mixed T"};

struct Bench {
    std::vector<Shard> shards;
    int n_rows = 0;
    bool real = false;
    const uint4* hidden = nullptr;
    const uint64_t *seeds = nullptr, *pos = nullptr;
    std::array<const float*, 3> temps{};
    std::array<std::array<const double*, 2>, 3> remote{};  // [temperature][k = 1, 8]
    std::array<std::vector<std::array<TopK, kRanks>>, 3> ref; // [temperature][row][rank]
    Work w;
    cudaEvent_t ev[2];

    void load_batch(int first, int M, int cfg, const double* thresholds) const {
        load_batch_kernel<<<M, kXRow, 0, S>>>(hidden + static_cast<size_t>(first) * kXRow, seeds + first, pos + first, temps[cfg] + first,
                                              thresholds ? thresholds + first : nullptr, w.in);
    }
    std::vector<TopK> results(int M, int topk) const {
        const auto s = download(w.out_s, 16 * kSeeds);
        const auto id = download(w.out_id, 16 * kSeeds);
        std::vector<TopK> out(M);
        for (int m = 0; m < M; ++m) for (int i = 0; i < kSeeds; ++i) out[m].c[i] = i < topk ? Cand{s[m * kSeeds + i], id[m * kSeeds + i]} : Cand{kNone, INT_MAX};
        return out;
    }
    double timed(const Graph& g, int first, int M, int cfg) const { // milliseconds
        flush_l2_kernel<<<g_sms * 4, 256, 0, S>>>(w.flush);
        load_batch(first, M, cfg, remote[cfg][0]);
        CUDA(cudaEventRecord(ev[0], S));
        CUDA(cudaGraphLaunch(g.exec, S));
        CUDA(cudaEventRecord(ev[1], S));
        sync();
        float ms = 0.0f;
        CUDA(cudaEventElapsedTime(&ms, ev[0], ev[1]));
        return ms;
    }

    void check_int8(int first, int M, int cfg, int r) const {
        const auto s = download(w.arg_s, 16);
        const auto id = download(w.arg_id, 16);
        for (int m = 0; m < M; ++m) {
            const Cand& want = ref[cfg][first + m][r].c[0];
            if (!same_bits(s[m], want.s) || id[m] != want.id) fail("the production INT8 head differs from the dense reference, row " + std::to_string(first + m));
        }
    }

    void reference();
    void thresholds();
    void screen_exactness();
    void audit();
    void poison();
    void pick_variant();
    bool timing();
};

void dense_logits(const Work& w, const Shard& s) {
    dense_kernel<<<(V / 8 + 7) / 8, 256, 0, S>>>(w.in.x, s.head, w.logits);
    CUDA(cudaPeekAtLastError());
}

void Bench::reference() {
    long rows = 0;
    for (auto& r : ref) r.resize(n_rows);
    for (int r = 0; r < kRanks; ++r) for (int first = 0; first < n_rows; first += 16) for (int cfg = 0; cfg < 3; ++cfg) {
        load_batch(first, 16, cfg, nullptr);
        if (cfg == 0) dense_logits(w, shards[r]);
        dense_topk_kernel<<<16, 256, 0, S>>>(w.logits, w.rows(shards[r]), w.out_s, w.out_id);
        launch_int8(w, shards[r], 16);
        sync();
        const auto top = results(16, kSeeds);
        for (int m = 0; m < 16; ++m, ++rows) ref[cfg][first + m][r] = top[m];
        check_int8(first, 16, cfg, r);
    }
    std::printf("reference: top-8 of the dense BF16 head, %d rows x 4 ranks x 3 temperature sets; the production INT8 head agrees on all %ld\n",
                n_rows, rows);
}

// Every rank runs up to its exact seeds, the best k of all 32 give the common threshold.
void Bench::thresholds() {
    for (int cfg = 0; cfg < 3; ++cfg) {
        std::vector<std::vector<double>> seen(n_rows);
        for (const Shard& s : shards) for (int first = 0; first < n_rows; first += 16) {
            load_batch(first, 16, cfg, nullptr);
            launch_g16(w, s, 16, 1, kSeed);
            sync();
            const auto v = download(w.seed_scores, 16 * kSeeds);
            for (int m = 0; m < 16; ++m) seen[first + m].insert(seen[first + m].end(), v.begin() + m * kSeeds, v.begin() + (m + 1) * kSeeds);
        }
        std::vector<double> t1, t8;
        int exact = 0;
        for (int n = 0; n < n_rows; ++n) {
            std::sort(seen[n].rbegin(), seen[n].rend());
            t1.push_back(seen[n][0]);
            t8.push_back(seen[n][kSeeds - 1]);
            exact += same_bits(seen[n][0], merge(ref[cfg][n].data()).c[0].s);
        }
        remote[cfg] = {upload(t1), upload(t8)};
        std::printf("seeds: %-7s the best exact seed is already the winner in %d of %d rows\n", kTempNames[cfg], exact, n_rows);
    }
}

void Bench::screen_exactness() {
    long checked = 0;
    std::printf("exactness: mean survivors per rank, T=1, stage 1 -> stage 2 (of %d)\n    M  own threshold, top-1   four ranks, top-1       four ranks, top-8\n", V);
    for (int M = 1; M <= 16; ++M) {
        const bool main_m = (M & (M - 1)) == 0;
        const int step = main_m ? 16 : 64;
        double n1[3] = {}, n2[3] = {};
        for (int cfg = 0; cfg < 3; ++cfg) for (int topk : {1, kSeeds}) for (int common = 0; common < 2; ++common) {
            long runs = 0;
            double s1 = 0.0, s2 = 0.0;
            for (int first = 0; first < n_rows; first += step) {
                std::vector<std::array<TopK, kRanks>> got(M);
                for (int r = 0; r < kRanks; ++r, ++runs) {
                    load_batch(first, M, cfg, common ? remote[cfg][topk > 1] : nullptr);
                    launch_g16(w, shards[r], M, topk);
                    sync();
                    const auto top = results(M, topk);
                    const auto n = download(w.n_surv, 2);
                    s1 += n[0];
                    s2 += n[1];
                    for (int m = 0; m < M; ++m) {
                        got[m][r] = top[m];
                        if (!common && !same(top[m], ref[cfg][first + m][r], topk)) {
                            fail("own threshold: M=" + std::to_string(M) + " " + kTempNames[cfg] + " top-" + std::to_string(topk) +
                                 " row " + std::to_string(first + m) + " rank " + std::to_string(r));
                        }
                    }
                }
                for (int m = 0; m < M; ++m, ++checked) {
                    if (!same(merge(got[m].data()), merge(ref[cfg][first + m].data()), topk)) {
                        fail("four ranks: M=" + std::to_string(M) + " " + kTempNames[cfg] + " top-" + std::to_string(topk) + " row " + std::to_string(first + m));
                    }
                }
            }
            const int column = common ? (topk > 1 ? 2 : 1) : (topk > 1 ? -1 : 0);
            if (cfg == 1 && column >= 0) { n1[column] = s1 / runs; n2[column] = s2 / runs; }
        }
        if (main_m) std::printf("   %2d  %8.0f -> %6.1f   %8.0f -> %6.1f   %8.0f -> %6.1f\n", M, n1[0], n2[0], n1[1], n2[1], n1[2], n2[2]);
    }
    std::printf("exactness: PASS, %ld row results bit-identical to the dense BF16 head (scores and ids), M = 1..16\n", checked);
}

// Open threshold: every row passes both stages. Checks both bounds and all exact products.
void Bench::audit() {
    float* y2 = dev<float>(16 * V);
    double use1 = 0.0, use2 = 0.0;
    long n = 0;
    for (const Shard& s : shards) {
        const auto b1 = download(s.bound1, V), b2 = download(s.bound2, V);
        for (int first = 0; first < n_rows; first += std::max(16, n_rows / 4)) {
            load_batch(first, 16, 0, nullptr);
            dense_logits(w, s);
            launch_g16(w, s, 16, 0, kAll, y2);
            sync();
            const auto y = download(w.logits, 16 * V), a = download(w.y1, 16 * V), b = download(y2, 16 * V);
            const auto xn = download(w.x_norms, 16);
            const auto ids = download(w.ids2, V);
            const auto exact = download(w.scores, 16 * static_cast<size_t>(V));
            if (download(w.n_surv, 2)[1] != V) fail("audit: an open threshold must keep every row");
            for (int m = 0; m < 16; ++m) for (int v = 0; v < V; ++v, ++n) {
                const size_t i = static_cast<size_t>(m) * V + v;
                use1 = std::max(use1, std::fabs(static_cast<double>(y[i]) - a[i]) / (static_cast<double>(b1[v]) * xn[m]));
                use2 = std::max(use2, std::fabs(static_cast<double>(y[i]) - b[i]) / (static_cast<double>(b2[v]) * xn[m]));
                if (!same_bits(exact[static_cast<size_t>(v) * 16 + m], y[static_cast<size_t>(m) * V + ids[v]])) fail("audit: exact product differs from the dense head");
            }
        }
    }
    CUDA(cudaFree(y2));
    if (!(use1 <= 1.0 && use2 <= 1.0)) fail("audit: an error exceeds its certified bound");
    std::printf("audit: %ld products; largest error / certified bound: stage 1 %.3f, stage 2 %.3f; exact stage bit-identical on all\n", n, use1, use2);
}

// A NaN in X must fault its own row only, a NaN in the head every row.
void Bench::poison() {
    const auto faulted = [](const TopK& t) { return ds41::numeric_guard::score_faulted(t.c[0].s); };
    const __nv_bfloat16 nan = __float2bfloat16_rn(std::numeric_limits<float>::quiet_NaN());
    load_batch(0, 16, 1, nullptr);
    CUDA(cudaMemcpyAsync(w.in.x + 5 * K + 77, &nan, sizeof(nan), cudaMemcpyHostToDevice, S));
    launch_g16(w, shards[0], 16, 1);
    sync();
    auto top = results(16, 1);
    for (int m = 0; m < 16; ++m) if (m == 5 ? !faulted(top[m]) : !same(top[m], ref[1][m][0], 1)) fail("NaN in one row of X");
    __nv_bfloat16* cell = shards[0].head + static_cast<size_t>(1234) * K + 77;
    const auto saved = download(cell, 1);
    CUDA(cudaMemcpy(cell, &nan, sizeof(nan), cudaMemcpyHostToDevice));
    shards[0].build();
    load_batch(0, 4, 1, remote[1][0]);
    launch_g16(w, shards[0], 4, 1);
    sync();
    top = results(4, 1);
    for (const TopK& t : top) if (!faulted(t)) fail("NaN in the head");
    CUDA(cudaMemcpy(cell, saved.data(), sizeof(nan), cudaMemcpyHostToDevice));
    shards[0].build();
    std::puts("faults: NaN in X flags its own row, NaN in the head flags every row");
}

void Bench::pick_variant() {
    for (int M : {4, 16}) {
        int& chosen = M <= 8 ? g_variant8 : g_variant16;
        double best = 1e9;
        int winner = 0;
        for (int i = 0; i < static_cast<int>(std::size(kVariants)); ++i) {
            chosen = i;
            const Graph g([&] { launch_g16(w, shards[0], M, 1, kStage1); });
            std::vector<double> t;
            for (int rep = 0; rep < 24; ++rep) t.push_back(timed(g, (rep * 16) % n_rows, M, 1));
            const double ms = quantile(t, 0.5);
            std::printf("stage 1, M=%-2d %s: %.4f ms = %.0f GB/s\n", M, kVariants[i].name, ms, static_cast<double>(V) * g16::kRowBytes / ms * 1e-6);
            if (ms < best) { best = ms; winner = i; }
        }
        chosen = winner;
    }
}

bool Bench::timing() {
    pick_variant();
    const char* names[3] = {"INT8 production", "g16 two-stage", "INT8 + new exact"};
    double gate_g16 = 0.0;
    std::printf("\nlatency of the slowest of four ranks, ms: median (p95) of %d batches\n   M       %-20s%-20s%-20s\n", n_rows / 16, names[0], names[1], names[2]);
    for (int M : {1, 2, 4, 8, 16}) {
        std::vector<std::unique_ptr<Graph>> graphs; // [rank * 3 + arm]
        for (const Shard& s : shards) {
            graphs.push_back(std::make_unique<Graph>([&] { launch_int8(w, s, M); }));
            graphs.push_back(std::make_unique<Graph>([&] { launch_g16(w, s, M, 1); }));
            graphs.push_back(std::make_unique<Graph>([&] { launch_int8_new_exact(w, s, M); }));
        }
        for (int cfg = 0; cfg < 2; ++cfg) {
            std::vector<double> t[3];
            for (int first = -32; first < n_rows; first += 16) { // two warm-up batches
                const int row = std::max(first, 0);
                double worst[3] = {};
                std::vector<std::array<TopK, kRanks>> got(M);
                for (int r = 0; r < kRanks; ++r) {
                    double ms[3] = {};
                    for (int i = 0; i < 6; ++i) { // A B C C B A
                        const int arm = i < 3 ? i : 5 - i;
                        ms[arm] += 0.5 * timed(*graphs[r * 3 + arm], row, M, cfg);
                        if (arm == 0) { check_int8(row, M, cfg, r); continue; }
                        const auto top = results(M, 1);
                        for (int m = 0; m < M; ++m) {
                            if (arm == 1) got[m][r] = top[m];
                            else if (!same(top[m], ref[cfg][row + m][r], 1)) fail("INT8 screen with the new exact stage");
                        }
                    }
                    for (int arm = 0; arm < 3; ++arm) worst[arm] = std::max(worst[arm], ms[arm]);
                }
                for (int m = 0; m < M; ++m) if (!same(merge(got[m].data()), merge(ref[cfg][row + m].data()), 1)) fail("timed g16 result");
                if (first >= 0) for (int arm = 0; arm < 3; ++arm) t[arm].push_back(worst[arm]);
            }
            std::printf("  %2d %s", M, kTempNames[cfg]);
            for (const auto& v : t) std::printf("   %.4f (%.4f)  ", quantile(v, 0.5), quantile(v, 0.95));
            std::puts("");
            if (M == 4) gate_g16 = std::max(gate_g16, quantile(t[1], 0.5));
        }
    }

    std::printf("\ng16 stages, M=4, T=1, cumulative median, slowest rank:");
    const char* stage_names[] = {"norm + stage 1", "+ seeds", "+ filter + stage 2", "+ exact + final"};
    for (int upto = kStage1; upto <= kAll; ++upto) {
        std::vector<std::unique_ptr<Graph>> graphs;
        for (const Shard& s : shards) graphs.push_back(std::make_unique<Graph>([&] { launch_g16(w, s, 4, 1, static_cast<Upto>(upto)); }));
        std::vector<double> t;
        for (int first = 0; first < n_rows; first += 16) {
            double worst = 0.0;
            for (const auto& g : graphs) worst = std::max(worst, timed(*g, first, 4, 1));
            t.push_back(worst);
        }
        std::printf("%s %s %.4f", upto ? "," : "", stage_names[upto], quantile(t, 0.5));
    }
    const bool ok = gate_g16 < kGateMs;
    std::printf("\n\nSPEED %s: g16 M=4 %.4f ms (worse of T=0 and T=1), limit %.2f ms.\n", ok ? "PASS" : "KILL", gate_g16, kGateMs);
    std::printf("The exchange of thresholds between the ranks is not included: %.4f ms remain for it.\n", std::max(0.0, kGateMs - gate_g16));
    return ok;
}

// ---------------------------------------------------------------------------------------- input
struct File {
    const uint8_t* data = nullptr;
    size_t size = 0;
    explicit File(const char* path) {
        const int fd = open(path, O_RDONLY);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0) fail(std::string("cannot open ") + path);
        size = static_cast<size_t>(st.st_size);
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) fail(std::string("cannot map ") + path);
        close(fd);
        data = static_cast<const uint8_t*>(p);
    }
};
const uint8_t* find_head(const File& f) {
    uint64_t n = 0;
    if (f.size > 8) std::memcpy(&n, f.data, 8);
    if (n == 0 || n > f.size - 8) fail("--head is not a safetensors file");
    const std::string header(reinterpret_cast<const char*>(f.data) + 8, n);
    const size_t at = header.find("\"head.weight\"");
    if (at == std::string::npos) fail("--head has no tensor head.weight");
    std::string entry = header.substr(at, header.find('}', at) - at);
    entry.erase(std::remove(entry.begin(), entry.end(), ' '), entry.end());
    const size_t off = entry.find("\"data_offsets\":[");
    if (off == std::string::npos || entry.find("\"BF16\"") == std::string::npos || entry.find("[129280,5120]") == std::string::npos) {
        fail("head.weight must be BF16 [129280, 5120]");
    }
    const uint64_t begin = std::strtoull(entry.c_str() + off + 16, nullptr, 10);
    const uint64_t bytes = static_cast<uint64_t>(kVocab) * K * 2;
    if (begin > f.size || 8 + n + begin + bytes > f.size) fail("--head is truncated");
    return f.data + 8 + n + begin;
}

int bench_main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0); // progress is visible in a log file
    const char *head_path = nullptr, *hidden_path = nullptr;
    for (int i = 1; i < argc; i += 2) {
        const std::string a = argv[i];
        if (i + 1 < argc && a == "--head") head_path = argv[i + 1];
        else if (i + 1 < argc && a == "--hidden") hidden_path = argv[i + 1];
        else fail("usage: bench_lmhead_g16_2stage_gpu [--head FILE --hidden FILE]");
    }
    if (!head_path != !hidden_path) fail("--head and --hidden go together");

    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    g_sms = prop.multiProcessorCount;
    CUDA(cudaStreamCreate(&S));
    const int xs = static_cast<int>(kXSmem), es = static_cast<int>(sizeof(ExactSmem));
    for (const Variant& v : kVariants) for (Stage1 k : {v.m8, v.m16}) CUDA(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, xs));
    CUDA(cudaFuncSetAttribute(g16_stage2_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, xs));
    CUDA(cudaFuncSetAttribute(g16_stage2_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, xs));
    CUDA(cudaFuncSetAttribute(g16_seed_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, es));
    CUDA(cudaFuncSetAttribute(g16_exact_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, es));

    Bench b;
    b.real = head_path != nullptr;
    CUDA(cudaEventCreate(&b.ev[0]));
    CUDA(cudaEventCreate(&b.ev[1]));
    for (int r = 0; r < kRanks; ++r) b.shards.push_back(make_shard(r));
    if (b.real) {
        const File head(head_path), hidden(hidden_path);
        const uint8_t* src = find_head(head);
        const size_t bytes = static_cast<size_t>(V) * K * 2;
        for (int r = 0; r < kRanks; ++r) CUDA(cudaMemcpy(b.shards[r].head, src + r * bytes, bytes, cudaMemcpyHostToDevice));
        if (hidden.size % (K * 2) != 0 || hidden.size < 16u * K * 2) fail("--hidden must be raw BF16 [N, 5120], N >= 16");
        b.n_rows = static_cast<int>(std::min<size_t>(hidden.size / (K * 2), 1024)) & ~15;
        auto* x = dev<__nv_bfloat16>(static_cast<size_t>(b.n_rows) * K);
        CUDA(cudaMemcpy(x, hidden.data, static_cast<size_t>(b.n_rows) * K * 2, cudaMemcpyHostToDevice));
        b.hidden = reinterpret_cast<const uint4*>(x);
    } else {
        b.n_rows = 256;
        auto* x = dev<__nv_bfloat16>(static_cast<size_t>(b.n_rows) * K);
        for (const Shard& s : b.shards) synth_head_kernel<<<V, 256, 0, S>>>(s.head, s.off);
        synth_hidden_kernel<<<b.n_rows, 256, 0, S>>>(x);
        b.hidden = reinterpret_cast<const uint4*>(x);
    }
    for (const Shard& s : b.shards) s.build();

    std::vector<uint64_t> seeds, pos;
    std::vector<float> temps[3];
    const float mixed[] = {0.0f, 0.3f, 0.7f, 1.0f, 1.5f, 2.0f};
    for (int n = 0; n < b.n_rows; ++n) {
        seeds.push_back(0x9E3779B97F4A7C15ull * static_cast<uint64_t>(n / 16 + 1));
        pos.push_back(1000u + static_cast<uint64_t>(n));
        temps[0].push_back(0.0f);
        temps[1].push_back(1.0f);
        temps[2].push_back(mixed[n % 6]);
    }
    b.seeds = upload(seeds);
    b.pos = upload(pos);
    for (int cfg = 0; cfg < 3; ++cfg) b.temps[cfg] = upload(temps[cfg]);

    std::printf("%s, %d SMs, %s data, %d rows of X, planes 2 x %.1f MB per rank\n", prop.name, g_sms, b.real ? "real" : "SYNTHETIC", b.n_rows,
                static_cast<double>(V) * g16::kRowBytes * 1e-6);
    b.reference();
    b.thresholds();
    b.screen_exactness();
    b.audit();
    b.poison();
    if (!b.real) {
        std::puts("EXACTNESS PASS (synthetic). No speed verdict: it needs --head and --hidden.");
        return 0;
    }
    const bool fast = b.timing();
    std::printf("EXACTNESS PASS, SPEED %s\n", fast ? "PASS" : "KILL");
    return fast ? 0 : 3;
}

} // namespace
int bench_lmhead_g16_main(int argc, char** argv) { return bench_main(argc, argv); }
} // namespace ds41::runtime

int main(int argc, char** argv) { return ds41::runtime::bench_lmhead_g16_main(argc, argv); }
