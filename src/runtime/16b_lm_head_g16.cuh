// Two-stage 4-bit certified LM head (DS41_LMHEAD_G16=1, M <= 16). Codec, layout and bounds:
// include/ds41_lmhead_g16.hpp. Policy, threshold exchange and scratch: include/ds41_lmhead_g16_rt.hpp.
// tests/bench_lmhead_g16_2stage_gpu.cu checks and times exactly these kernels.
//
//   norm      |x| per row                                         kernel of the INT8 head
//   stage 1   coarse plane, all rows       93.1 MB per rank       upper bounds + best tile rows
//   seeds     exact BF16 scores of the 8 best stage-1 rows        lower threshold per row of X
//   exchange  4 bytes per row and rank, only inside the ring argmax path: largest threshold wins
//   filter    upper bound >= threshold                            kernel of the INT8 head
//   stage 2   residual plane of survivors  2,880 B/row            tighter upper bounds
//   exact     BF16 rows of survivors       10,240 B/row           same bits as the dense head
//   final     best row by (score, smaller id)
//
// Every launch may be captured in a CUDA graph: fixed addresses and grids, no host round trip. The
// chain is a PDL chain. Its members wait for their predecessor before they touch anything mutable.
namespace g16rt {

namespace g16  = ds41::lmhead_g16;
namespace cert = ds41::cert_p17c;
using g16::kSeeds;

constexpr int K = g16::kHidden, V = g16::kVocabLocal;
constexpr int kXRow = K / 8;              // uint4 per BF16 row
constexpr double kNone = g16::kNoScore;   // "no score", as in the INT8 head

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
// topk = 0 leaves the threshold open, so that every row passes both stages (audit in the benchmark).
__global__ __launch_bounds__(256) void g16_seed_kernel(
    const uint4* __restrict__ X, const uint4* __restrict__ head, Rows rows, const uint64_t* __restrict__ cand, int n_cand,
    unsigned long long* __restrict__ best_lb, float* __restrict__ wire, double* __restrict__ seed_scores, int topk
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
        const double own = topk > 0 ? sm.score[topk - 1] : kNone;
        best_lb[m] = cert::cuda::p17c_f64_to_ordered_u64(own);
        wire[m]    = g16::wire_threshold(own);
        if (seed_scores) for (int i = 0; i < kSeeds; ++i) seed_scores[m * kSeeds + i] = sm.score[i];
    }
    prim::pdl_launch_dependents<true>();
}

// Raises the own thresholds to the maximum over the ranks. 16 threads, one per row of X.
__global__ void g16_merge_kernel(const float* __restrict__ gathered, unsigned long long* __restrict__ best_lb, int M) {
    prim::pdl_wait<true>();
    const int m = threadIdx.x;
    if (m < M) {
        const double own = cert::cuda::p17c_ordered_u64_to_f64(best_lb[m]);
        best_lb[m] = cert::cuda::p17c_f64_to_ordered_u64(g16::merge_threshold(own, gathered, M, m));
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

// Best topk survivors of row m, written with the given stride per row. A row of X that lost all its
// candidates to the thresholds of the other ranks reports kNone, which loses their reduction.
__global__ __launch_bounds__(256) void g16_final_kernel(
    const double* __restrict__ scores, const int32_t* __restrict__ ids, const int32_t* __restrict__ n_surv, Rows rows,
    double* __restrict__ out_s, int32_t* __restrict__ out_id, int topk, int stride
) {
    __shared__ Cand sm[8];
    prim::pdl_wait<true>();
    const int m = blockIdx.x, n = *n_surv;
    const bool norm_ok = ds41::numeric_guard::row_norm_ok(rows.x_norms[m]);
    Cand last{CUDART_INF, -1};
    for (int i = 0; i < topk; ++i) {
        last = next_best([&](int j) { return Cand{scores[static_cast<size_t>(j) * 16 + m], rows.vocab_off + ids[j]}; }, n, last, sm);
        if (threadIdx.x != 0) continue;
        const bool none = !(last.s > kNone);
        const bool ok   = norm_ok && (none || !ds41::numeric_guard::score_faulted(last.s));
        out_s[m * stride + i]  = ok ? last.s : ds41::numeric_guard::fault_score();
        out_id[m * stride + i] = none ? rows.vocab_off : last.id;
        if (!ok) ds41::router_guard::report_head(m);
    }
    prim::pdl_launch_dependents<true>();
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

// ------------------------------------------------------------------------------------- launches
struct Pass { // everything one pass reads and writes, all on the device
    const __nv_bfloat16* x = nullptr;     // [M, K] hidden states after the final norm
    const uint64_t *seeds = nullptr, *pos = nullptr;
    const float* temps = nullptr;
    const __nv_bfloat16* head = nullptr;  // [V, K]
    LmHeadG16View planes{};

    float* x_norms = nullptr;             // [16]
    unsigned long long *best_lb = nullptr, *seed_v = nullptr; // [16]
    int32_t* n_surv = nullptr;            // [3]
    float *y1 = nullptr, *ub1 = nullptr;  // [16, V]
    uint64_t* cand = nullptr;             // [16, scan warps]
    double* scores = nullptr;             // [V, 16]
    int32_t *ids1 = nullptr, *masks1 = nullptr, *ids2 = nullptr, *masks2 = nullptr; // [V]
    float *wire = nullptr, *gathered = nullptr; // [16], [ranks, 16]
    double* out_s = nullptr;              // [16, out_stride]
    int32_t* out_id = nullptr;
    int out_stride = 1;
    double* seed_scores = nullptr;        // [16, 8], optional
    float* y2 = nullptr;                  // [16, V], optional

    int sms = 48, scan_warps = 16;
    cudaStream_t stream = nullptr;

    // scratch: ScratchLayout::bytes, survivors: kSurvivorInts
    void bind_scratch(void* scratch, int32_t* survivors) {
        const g16::ScratchLayout at = g16::scratch_layout(sms);
        auto* base = static_cast<uint8_t*>(scratch);
        scores = reinterpret_cast<double*>(base + at.scores);
        cand   = reinterpret_cast<uint64_t*>(base + at.cand);
        y1     = reinterpret_cast<float*>(base + at.y1);
        ub1    = reinterpret_cast<float*>(base + at.ub1);
        ids1 = survivors; masks1 = ids1 + V; ids2 = masks1 + V; masks2 = ids2 + V;
    }
    Rows rows() const { return {x_norms, seeds, pos, temps, planes.vocab_offset}; }
    const uint4* x4() const { return reinterpret_cast<const uint4*>(x); }
    const uint4* head4() const { return reinterpret_cast<const uint4*>(head); }
};

using ScanKernel = void (*)(const uint4*, const uint8_t*, const float*, Rows, float*, float*, uint64_t*, int);
inline ScanKernel scan_kernel(int warps, int M) {
    switch (warps) {
        case 24: return M <= 8 ? g16_stage1_kernel<8, 24, 2> : g16_stage1_kernel<16, 24, 2>;
        case 8:  return M <= 8 ? g16_stage1_kernel<8, 8, 5> : g16_stage1_kernel<16, 8, 5>;
        default: return M <= 8 ? g16_stage1_kernel<8, 16, 2> : g16_stage1_kernel<16, 16, 2>;
    }
}
constexpr size_t kScanSmem = static_cast<size_t>(K) * 8 * 2; // X as MMA fragments, 80 KB

// Once per process, before the first launch or capture.
inline cudaError_t configure() {
    cudaError_t first = cudaSuccess;
    const auto set = [&](auto* kernel, size_t bytes) {
        const cudaError_t st = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
        if (first == cudaSuccess) first = st;
    };
    for (int warps : {8, 16, 24}) for (int M : {8, 16}) set(scan_kernel(warps, M), kScanSmem);
    set(g16_stage2_kernel<8>, kScanSmem);
    set(g16_stage2_kernel<16>, kScanSmem);
    set(g16_seed_kernel, sizeof(ExactSmem));
    set(g16_exact_kernel, sizeof(ExactSmem));
    return first;
}

template <class... E, class... A>
inline cudaError_t pdl(cudaStream_t stream, int grid, int threads, size_t smem, void (*kernel)(E...), A&&... args) {
    return ds41::pdl_epilogue::launch_pdl_kernel<true>(dim3(grid), dim3(threads), smem, stream, kernel, std::forward<A>(args)...);
}

#define DS41_G16_TRY(call) do { const cudaError_t st_ = (call); if (st_ != cudaSuccess) return st_; } while (0)

// Exact scores of the survivors, then the best topk of them.
inline cudaError_t launch_exact(const Pass& p, int M, int topk, const int32_t* ids, const int32_t* masks, const int32_t* n) {
    DS41_G16_TRY(pdl(p.stream, p.sms, 256, sizeof(ExactSmem), g16_exact_kernel, p.x4(), p.head4(), p.rows(), ids, masks, n, p.scores, M));
    if (topk == 0) return cudaSuccess;
    return pdl(p.stream, M, 256, 0, g16_final_kernel, p.scores, ids, n, p.rows(), p.out_s, p.out_id, topk, p.out_stride);
}

enum class Upto { kScan, kSeeds, kStage2, kAll };

// exchange(own, all_ranks, bytes_per_rank) -> bool gathers the thresholds in the stream, nullptr keeps
// the own ones. A failed exchange returns cudaErrorUnknown; the caller knows its own transport.
template <class Exchange>
inline cudaError_t launch(const Pass& p, int M, int topk, Exchange&& exchange, Upto upto = Upto::kAll) {
    if (M < 1 || M > g16::kMaxRows || topk < 0 || topk > g16::kMaxTopK || !p.planes.valid()) return cudaErrorInvalidValue;
    DS41_G16_TRY(pdl(p.stream, M, 256, 0, rt_cert_int8_xnorm_init_kernel<true>, p.x, p.x_norms, p.best_lb, p.seed_v, p.n_surv, M, K));
    DS41_G16_TRY(pdl(p.stream, p.sms, p.scan_warps * 32, kScanSmem, scan_kernel(p.scan_warps, M), p.x4(), p.planes.coarse, p.planes.bound1,
                     p.rows(), p.y1, p.ub1, p.cand, M));
    if (upto == Upto::kScan) return cudaSuccess;
    DS41_G16_TRY(pdl(p.stream, M, 256, sizeof(ExactSmem), g16_seed_kernel, p.x4(), p.head4(), p.rows(), p.cand, p.sms * p.scan_warps,
                     p.best_lb, p.wire, p.seed_scores, topk));
    if (upto == Upto::kSeeds) return cudaSuccess;
    if constexpr (!std::is_same_v<std::decay_t<Exchange>, std::nullptr_t>) {
        if (!exchange(static_cast<const float*>(p.wire), p.gathered, g16::threshold_bytes(M))) return cudaErrorUnknown;
        DS41_G16_TRY(pdl(p.stream, 1, g16::kMaxRows, 0, g16_merge_kernel, p.gathered, p.best_lb, M));
    }
    DS41_G16_TRY(pdl(p.stream, (V + 255) / 256, 256, 0, cert::cuda::p17c_cert_filter_f32_m16_kernel<true>, p.ub1, p.best_lb, p.ids1, p.masks1,
                     p.n_surv, M, V, V));
    DS41_G16_TRY(pdl(p.stream, p.sms, 512, kScanSmem, M <= 8 ? g16_stage2_kernel<8> : g16_stage2_kernel<16>, p.x4(), p.planes.residual,
                     p.planes.bound2, p.rows(), p.y1, p.best_lb, p.ids1, p.masks1, p.n_surv, p.ids2, p.masks2, p.y2, M));
    if (upto == Upto::kStage2) return cudaSuccess;
    return launch_exact(p, M, topk, p.ids2, p.masks2, p.n_surv + 1);
}
#undef DS41_G16_TRY

} // namespace g16rt
