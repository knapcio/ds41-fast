// Two-stage 4-bit certified LM head (DS41_LMHEAD_G16=1), for up to DS41_LMHEAD_G16_MAX_M = 64 rows.
// More than 16 rows are 2 to 4 tiles of 16 that share every load of the planes. Codec, layout and bounds:
// include/ds41_lmhead_g16.hpp. Policy, threshold exchange and scratch: include/ds41_lmhead_g16_rt.hpp.
// tests/bench_lmhead_g16_2stage_gpu.cu checks and times exactly these kernels.
//
//   norm      |x| per row                                         kernel of the INT8 head
//   stage 1   coarse plane, all rows       93.1 MB (4 ranks)      upper bounds + best tile rows
//   seeds     exact BF16 scores of the 8 best stage-1 rows        lower threshold per row of X
//   exchange  4 bytes per row and rank, only inside the ring argmax path: largest threshold wins
//   filter    upper bound >= threshold                            kernel of the INT8 head
//   stage 2   residual plane of survivors  2,880 B/row            tighter upper bounds
//   exact     BF16 rows of survivors       10,240 B/row           same bits as the dense head
//   final     best row by (score, smaller id)
//
// The shard of four ranks has 32,320 rows, known to the kernels at compile time. The shards of three ranks
// (43,104, 43,104, 43,072 rows) and two ranks (64,640 rows) pass their row count as one more argument (ShardRows).
//
// Every launch may be captured in a CUDA graph: fixed addresses and grids, no host round trip. The
// chain is a PDL chain. Its members wait for their predecessor before they touch anything mutable.
namespace g16rt {

namespace g16  = ds41::lmhead_g16;
namespace cert = ds41::cert_p17c;
using g16::kSeeds;

constexpr int K = g16::kHidden;
constexpr int kXRow = K / 8;              // uint4 per BF16 row
constexpr double kNone = g16::kNoScore;   // "no score", as in the INT8 head

// MT = 8, 16, 32, 48 or 64: rows of X a kernel is compiled for.
template <int MT> inline constexpr int kTiles = MT <= 16 ? 1 : MT / 16;  // tensor-core tiles of 16 rows
template <int MT> inline constexpr int kFragWords = MT == 8 ? 2 : 4;     // see g16::xfrag_index
template <int MT> inline constexpr int kScoreRow = MT <= 16 ? g16::kMaxRows : g16::kMaxWideRows; // scores per survivor
template <int MT> using RowMask = std::conditional_t<(MT <= 16), int32_t, uint64_t>;

// Rows of the head shard, V in the kernels: also the stride of y1, ub1 and y2. N... is the last argument pack of a
// kernel. Empty: the constant of four ranks, without an argument. int: the argument.
// RowOrder: the rows of both planes are in another order, row p of them is row ids[p] of the shard. bound1, bound2, y1,
// ub1, y2 and ids1 follow the planes. The noise, the seeds and ids2 count rows of the shard, so nothing behind them sees
// the order. The drafter reads the coarse plane too and writes its scores by row of the shard.
struct RowOrder { int n; const int32_t* ids; };
template <class... N> struct ShardRows;
template <> struct ShardRows<> {
    __device__ constexpr operator int() const { return g16::kVocabLocal; }
    __device__ constexpr int row(int p) const { return p; }
    __device__ __forceinline__ int2 pair(int p) const { return make_int2(p, p + 1); } // rows of the shard behind p and p + 1, p even
};
template <> struct ShardRows<int> {
    int n;
    __device__ constexpr operator int() const { return n; }
    __device__ constexpr int row(int p) const { return p; }
    __device__ __forceinline__ int2 pair(int p) const { return make_int2(p, p + 1); }
};
template <> struct ShardRows<RowOrder> {
    RowOrder order;
    __device__ constexpr operator int() const { return order.n; }
    __device__ __forceinline__ int row(int p) const { return order.ids[p]; }
    __device__ __forceinline__ int2 pair(int p) const { return __ldg(reinterpret_cast<const int2*>(order.ids + p)); }
};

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

// 16 k16 steps of one warp: MT rows of X times 8 columns of W. Every tile of X has its own accumulator.
template <int MT>
__device__ __forceinline__ void mma_chunk(const Chunk& q, const uint32_t* xf, float (&d)[kTiles<MT>][4]) {
    constexpr int WORDS = kFragWords<MT>, TILES = kTiles<MT>;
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
            #pragma unroll
            for (int j = 0; j < TILES; ++j) {
                const uint32_t* x = xf + (step * TILES + j) * 32 * WORDS;
                if constexpr (WORDS == 2) {
                    const uint2 a = *reinterpret_cast<const uint2*>(x);
                    dspark_int8::mma_m16n8k16_bf16(d[j][0], d[j][1], d[j][2], d[j][3], a.x, 0u, a.y, 0u, b0, b1);
                } else {
                    const uint4 a = *reinterpret_cast<const uint4*>(x);
                    dspark_int8::mma_m16n8k16_bf16(d[j][0], d[j][1], d[j][2], d[j][3], a.x, a.y, a.z, a.w, b0, b1);
                }
            }
        }
    }
}

// Every warp streams its own groups of 8 rows with DEPTH chunks in flight. One CTA fills an SM, X
// stays in shared memory as MMA fragments: all of K for M <= 8, one of PARTS slices at a time above.
// Calls emit(group, d) with the products of each group: d[j] are this lane's four of tile j.
template <int MT> inline constexpr int kXParts = MT == 8 ? 1 : MT == 16 ? 2 : MT == 32 ? 5 : 10;
template <int MT> inline constexpr size_t kXSmem = static_cast<size_t>(K) * 2 * MT / kXParts<MT>; // 80, 80, 64, 48, 64 KB

template <int MT, int DEPTH, bool WAIT, class Plane, class Emit>
__device__ __forceinline__ void scan_groups(Plane plane, const uint4* X, int M, int groups, Emit emit) {
    constexpr int WORDS = kFragWords<MT>, TILES = kTiles<MT>, PARTS = kXParts<MT>, CHUNKS = g16::kSupers / PARTS;
    static_assert(g16::kSupers % PARTS == 0 && CHUNKS % DEPTH == 0);
    extern __shared__ __align__(16) uint32_t xf[]; // [CHUNKS * 16][TILES][32][WORDS]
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
                const int m = j / PER_ROW, k = j % PER_ROW;
                uint32_t* dst = xf + (TILES == 1 ? g16::xfrag_index(WORDS, m, k >> 1, j & 1, 0)
                                                 : g16::xfrag_index(WORDS, m & 15, (k >> 1) * TILES + (m >> 4), k & 1, 0));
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
        if constexpr (TILES > 1) { if (r * stride + static_cast<int>(blockIdx.x) >= groups) break; } // the whole CTA is done
        float d[TILES][4] = {};
        for (int part = 0; part < PARTS; ++part) {
            if constexpr (PARTS > 1) {
                if (r + part > 0) { __syncthreads(); load_x(part); __syncthreads(); }
            }
            if (!active) continue;
            for (int s = 0; s < CHUNKS; s += DEPTH) {
                #pragma unroll
                for (int i = 0; i < DEPTH; ++i) {
                    mma_chunk<MT>(q[i], xf + ((s + i) * 16 * TILES * 32 + lane) * WORDS, d);
                    fetch(q[i]);
                }
            }
        }
        if (active) emit(group, d);
    }
}

// Rows of X without data (m >= M) leave garbage in their own rows of the product only.
template <int MT, int WARPS, int DEPTH, class... N>
__global__ __launch_bounds__(WARPS * 32, 1) void g16_stage1_kernel(
    const uint4* __restrict__ X, const uint8_t* __restrict__ coarse, const float* __restrict__ bound1, Rows rows,
    float* __restrict__ y1, float* __restrict__ ub1, uint64_t* __restrict__ cand, int M, N... vocab_rows
) {
    const ShardRows<N...> V{vocab_rows...};
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    uint64_t best[MT / 8] = {};
    scan_groups<MT, DEPTH, true>(CoarsePlane{coarse}, X, M, V / g16::kTileRows, [&](int tile, const float (&d)[kTiles<MT>][4]) {
        const int p = tile * g16::kTileRows + 2 * t;
        const int2 pair = V.pair(p);
        #pragma unroll
        for (int h = 0; h < MT / 8; ++h) {
            const int m = g + 8 * h;
            if (m >= M) continue;
            const Row row(rows, m);
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int v = e == 0 ? pair.x : pair.y;
                float lb, ub, mid;
                const float y = d[h >> 1][2 * (h & 1) + e];
                row.bounds(y, bound1[p + e], rows.vocab_off + v, lb, ub, mid);
                y1[m * V + p + e]  = y;
                ub1[m * V + p + e] = ub;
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

template <int MT> struct Keep { // rows of X that still need column 2t (e = 0) and 2t+1 (e = 1) of a lane
    uint64_t rows[2] = {};
    __device__ __forceinline__ void add(int m, int e) { rows[e] |= 1ull << m; }
    __device__ __forceinline__ void merge(int off) {
        rows[0] |= __shfl_xor_sync(0xFFFFFFFFu, rows[0], off);
        rows[1] |= __shfl_xor_sync(0xFFFFFFFFu, rows[1], off);
    }
    __device__ __forceinline__ uint64_t get(int e) const { return rows[e]; }
};
struct Keep16 {
    uint32_t rows = 0u;
    __device__ __forceinline__ void add(int m, int e) { rows |= 1u << (m + 16 * e); }
    __device__ __forceinline__ void merge(int off) { rows |= __shfl_xor_sync(0xFFFFFFFFu, rows, off); }
    __device__ __forceinline__ uint32_t get(int e) const { return (rows >> (16 * e)) & 0xFFFFu; }
};
template <> struct Keep<8> : Keep16 {};
template <> struct Keep<16> : Keep16 {};

template <int MT, class... N>
__global__ __launch_bounds__(512, 1) void g16_stage2_kernel(
    const uint4* __restrict__ X, const uint8_t* __restrict__ residual, const float* __restrict__ bound2, Rows rows,
    const float* __restrict__ y1, const unsigned long long* __restrict__ best_lb,
    const int32_t* __restrict__ ids1, const RowMask<MT>* __restrict__ masks1, int32_t* __restrict__ n_surv,
    int32_t* __restrict__ ids2, RowMask<MT>* __restrict__ masks2, float* __restrict__ y2_out, int M, N... vocab_rows
) {
    const ShardRows<N...> V{vocab_rows...};
    prim::pdl_wait<true>();
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, n = n_surv[0];
    scan_groups<MT, 2, false>(ResidualPlane{residual, ids1, n}, X, M, (n + 7) / 8, [&](int group, const float (&d)[kTiles<MT>][4]) {
        Keep<MT> keep;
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
                const int p = ids1[i];
                const float y = y1[m * V + p] + d[h >> 1][2 * (h & 1) + e];
                float lb, ub, mid;
                row.bounds(y, bound2[p], rows.vocab_off + V.row(p), lb, ub, mid);
                if (ub >= threshold) keep.add(m, e);
                if (y2_out) y2_out[m * V + p] = y;
            }
        }
        #pragma unroll
        for (int off = 4; off < 32; off <<= 1) keep.merge(off);
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const auto mask = keep.get(e);
            if (g != 0 || mask == 0u) continue;
            const int slot = atomicAdd(n_surv + 1, 1);
            ids2[slot]   = V.row(ids1[group * 8 + 2 * t + e]);
            masks2[slot] = static_cast<RowMask<MT>>(mask);
        }
    });
    prim::pdl_launch_dependents<true>();
}

// Filter for more than 16 rows: the kernel of the INT8 head with 64-bit masks, as a member of the PDL chain.
template <class... N>
__global__ __launch_bounds__(256) void g16_filter_wide_kernel(
    const float* __restrict__ ub1, const unsigned long long* __restrict__ best_lb, int32_t* __restrict__ ids,
    uint64_t* __restrict__ masks, int32_t* __restrict__ n_surv, int M, N... vocab_rows
) {
    const ShardRows<N...> V{vocab_rows...};
    __shared__ float threshold[g16::kMaxWideRows];
    prim::pdl_wait<true>();
    const int tid = threadIdx.x, lane = tid & 31, v = blockIdx.x * 256 + tid;
    if (tid < M) threshold[tid] = __double2float_rd(cert::cuda::p17c_ordered_u64_to_f64(best_lb[tid]));
    __syncthreads();
    uint64_t mask = 0u;
    if (v < V) for (int m = 0; m < M; ++m) if (ub1[m * V + v] >= threshold[m]) mask |= 1ull << m;
    const unsigned active = __ballot_sync(0xFFFFFFFFu, mask != 0u);
    if (active != 0u) {
        const int first = __ffs(static_cast<int>(active)) - 1;
        int slot = lane == first ? atomicAdd(n_surv, __popc(active)) : 0;
        slot = __shfl_sync(0xFFFFFFFFu, slot, first) + __popc(active & ((1u << lane) - 1u));
        if (mask != 0u) { ids[slot] = v; masks[slot] = mask; }
    }
    prim::pdl_launch_dependents<true>();
}

// ---------------------------------------------------------------------- selection and exact rows
struct Cand { double s; int32_t id; };
__host__ __device__ __forceinline__ bool better(const Cand& a, const Cand& b) {
    return a.s > b.s || (a.s == b.s && a.id < b.id);
}

template <int TILES> struct ExactSmem {
    static constexpr int STEPS = TILES == 1 ? 80 : 40; // k16 steps per slice of K
    uint4    w[STEPS][2][8];         // [k16 step][half][column]
    uint32_t x[STEPS * TILES][32][4]; // MMA fragments of X: [k16 step][tile]
    double   score[kSeeds];
    int32_t  id[8];                  // rows of the head, < 0: none
    std::conditional_t<TILES == 1, uint32_t, uint64_t> mask[8];
    Cand     best[8];
};
static_assert(sizeof(ExactSmem<1>) <= 99 * 1024 && sizeof(ExactSmem<4>) <= 99 * 1024); // limit of sm_12x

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

// Exact products of M rows of X and the 8 rows sm.id of the BF16 head, 256 threads. Warp j < TILES
// takes rows 16j to 16j+15. Its k16 steps run in ascending order from zero, exactly like the dense
// tensor-core head, so the FP32 results have the same bits. Every other thread only moves data: W is
// one slice of K ahead, and so is X if it is a single tile. The four products of a lane are rows
// g, g+8 of its tile and columns 2t, 2t+1.
template <int TILES>
__device__ __forceinline__ void exact_rows(const uint4* X, int M, const uint4* head, ExactSmem<TILES>& sm, float (&d)[4]) {
    constexpr int STEPS = ExactSmem<TILES>::STEPS, PER_ROW = 2 * STEPS, PARTS = kXRow / PER_ROW;
    constexpr int WN = 8 * PER_ROW, WQ = (WN + 255) / 256, XQ = (16 * TILES * PER_ROW + 255) / 256, XB = TILES == 1 ? XQ : 5;
    static_assert(XQ % XB == 0);
    const int tid = threadIdx.x;
    const uint64_t pol = prim::evict_first_pol();
    uint4 w[WQ], x[XB];
    auto fetch_x = [&](int part, int base) {
        #pragma unroll
        for (int q = 0; q < XB; ++q) {
            const int i = (base + q) * 256 + tid, m = i / PER_ROW;
            if (m < M) x[q] = __ldg(X + m * kXRow + part * PER_ROW + i % PER_ROW);
        }
    };
    auto store_x = [&](int base) {
        #pragma unroll
        for (int q = 0; q < XB; ++q) {
            const int i = (base + q) * 256 + tid, r = i % PER_ROW, m = i / PER_ROW;
            if (m >= M) continue;
            uint32_t* dst = &sm.x[0][0][0] + (TILES == 1 ? g16::xfrag_index(4, m, r >> 1, r & 1, 0)
                                                         : g16::xfrag_index(4, m & 15, (r >> 1) * TILES + (m >> 4), r & 1, 0));
            dst[0] = x[q].x; dst[4] = x[q].y; dst[8] = x[q].z; dst[12] = x[q].w;
        }
    };
    auto fetch = [&](int part) {
        #pragma unroll
        for (int q = 0; q < WQ; ++q) {
            const int i = q * 256 + tid;
            if (WN % 256 != 0 && i >= WN) continue;
            const int id = sm.id[i / PER_ROW];
            w[q] = id < 0 ? make_uint4(0u, 0u, 0u, 0u)
                          : prim::ld_u4_pol(head + static_cast<size_t>(id) * kXRow + part * PER_ROW + i % PER_ROW, pol);
        }
        if constexpr (TILES == 1) fetch_x(part, 0);
    };
    fetch(0);
    d[0] = d[1] = d[2] = d[3] = 0.0f;
    for (int part = 0; part < PARTS; ++part) {
        #pragma unroll
        for (int q = 0; q < WQ; ++q) {
            const int i = q * 256 + tid, r = i % PER_ROW;
            if (WN % 256 != 0 && i >= WN) continue;
            sm.w[r >> 1][r & 1][i / PER_ROW] = w[q];
        }
        if constexpr (TILES == 1) store_x(0);
        if (part < PARTS - 1) fetch(part + 1);
        if constexpr (TILES > 1) for (int base = 0; base < XQ; base += XB) { fetch_x(part, base); store_x(base); }
        __syncthreads();
        if (tid < 32 * TILES) {
            const int lane = TILES == 1 ? tid : tid & 31;
            for (int s = 0; s < STEPS; ++s) {
                const uint4 a = *reinterpret_cast<const uint4*>(sm.x[TILES == 1 ? s : s * TILES + (tid >> 5)][lane]);
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(sm.w[s][0])[lane];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(sm.w[s][1])[lane];
                dspark_int8::mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], a.x, a.y, a.z, a.w, b0, b1);
            }
        }
        __syncthreads();
    }
}

#if defined(DS41_PACKED_BF16_HPP_INCLUDED)
// Stage B W1: Exact 0-ULP 12-Bit Packed BF16 Exact-Row Path (-25% LM-head RAM & BW!).
// Attribution / Credit: Christopher Owen (`spark-ds41f` `packed_bf16.py`, Apache-2.0).
// Unpacks 8 consecutive BF16 values per 12 bytes inline into `uint4` shared-memory
// fragments so every MMA step runs in identical ascending k16 order (0-ULP bit-exact!).
template <int TILES>
__device__ __forceinline__ void exact_rows_packed12(
    const uint4* X, int M, ::ds41::packed_bf16::PackedBf16DeviceView head12, ExactSmem<TILES>& sm, float (&d)[4]
) {
    constexpr int STEPS = ExactSmem<TILES>::STEPS, PER_ROW = 2 * STEPS, PARTS = kXRow / PER_ROW;
    constexpr int WN = 8 * PER_ROW, WQ = (WN + 255) / 256, XQ = (16 * TILES * PER_ROW + 255) / 256, XB = TILES == 1 ? XQ : 5;
    static_assert(XQ % XB == 0);
    const int tid = threadIdx.x;
    uint4 w[WQ], x[XB];
    auto fetch_x = [&](int part, int base) {
        #pragma unroll
        for (int q = 0; q < XB; ++q) {
            const int i = (base + q) * 256 + tid, m = i / PER_ROW;
            if (m < M) x[q] = __ldg(X + m * kXRow + part * PER_ROW + i % PER_ROW);
        }
    };
    auto store_x = [&](int base) {
        #pragma unroll
        for (int q = 0; q < XB; ++q) {
            const int i = (base + q) * 256 + tid, r = i % PER_ROW, m = i / PER_ROW;
            if (m >= M) continue;
            uint32_t* dst = &sm.x[0][0][0] + (TILES == 1 ? g16::xfrag_index(4, m, r >> 1, r & 1, 0)
                                                         : g16::xfrag_index(4, m & 15, (r >> 1) * TILES + (m >> 4), r & 1, 0));
            dst[0] = x[q].x; dst[4] = x[q].y; dst[8] = x[q].z; dst[12] = x[q].w;
        }
    };
    auto fetch = [&](int part) {
        #pragma unroll
        for (int q = 0; q < WQ; ++q) {
            const int i = q * 256 + tid;
            if (WN % 256 != 0 && i >= WN) continue;
            const int id = sm.id[i / PER_ROW];
            if (id < 0) {
                w[q] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                uint32_t u[4];
                ::ds41::packed_bf16::load_packed12_bf16x8_words(head12, id, part * PER_ROW + i % PER_ROW, u);
                w[q] = make_uint4(u[0], u[1], u[2], u[3]);
            }
        }
        if constexpr (TILES == 1) fetch_x(part, 0);
    };
    fetch(0);
    d[0] = d[1] = d[2] = d[3] = 0.0f;
    for (int part = 0; part < PARTS; ++part) {
        #pragma unroll
        for (int q = 0; q < WQ; ++q) {
            const int i = q * 256 + tid, r = i % PER_ROW;
            if (WN % 256 != 0 && i >= WN) continue;
            sm.w[r >> 1][r & 1][i / PER_ROW] = w[q];
        }
        if constexpr (TILES == 1) store_x(0);
        if (part < PARTS - 1) fetch(part + 1);
        if constexpr (TILES > 1) for (int base = 0; base < XQ; base += XB) { fetch_x(part, base); store_x(base); }
        __syncthreads();
        if (tid < 32 * TILES) {
            const int lane = TILES == 1 ? tid : tid & 31;
            for (int s = 0; s < STEPS; ++s) {
                const uint4 a = *reinterpret_cast<const uint4*>(sm.x[TILES == 1 ? s : s * TILES + (tid >> 5)][lane]);
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(sm.w[s][0])[lane];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(sm.w[s][1])[lane];
                dspark_int8::mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], a.x, a.y, a.z, a.w, b0, b1);
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256) void g16_seed_packed12_kernel(
    const uint4* __restrict__ X, ::ds41::packed_bf16::PackedBf16DeviceView head12, Rows rows,
    const uint64_t* __restrict__ cand, int n_cand, unsigned long long* __restrict__ best_lb,
    float* __restrict__ wire, double* __restrict__ seed_scores, int topk
) {
    extern __shared__ ExactSmem<1> smem[];
    ExactSmem<1>& sm = smem[0];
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
    exact_rows_packed12(X + m * kXRow, 1, head12, sm, d);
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

template <int MT>
__global__ __launch_bounds__(256) void g16_exact_packed12_kernel(
    const uint4* __restrict__ X, ::ds41::packed_bf16::PackedBf16DeviceView head12, Rows rows,
    const int32_t* __restrict__ ids, const RowMask<MT>* __restrict__ masks, const int32_t* __restrict__ n_surv,
    double* __restrict__ scores, int M
) {
    constexpr int TILES = kTiles<MT>;
    extern __shared__ __align__(16) uint8_t exact_smem[];
    auto& sm = *reinterpret_cast<ExactSmem<TILES>*>(exact_smem);
    prim::pdl_wait<true>();
    const int tid = threadIdx.x, n = *n_surv, g = (TILES == 1 ? tid : tid & 31) >> 2, t = tid & 3;
    const int tile_row = TILES == 1 ? 0 : (tid >> 5) * 16;
    for (int first = blockIdx.x * 8; first < n; first += gridDim.x * 8) {
        if (tid < 8) {
            sm.id[tid]   = first + tid < n ? ids[first + tid] : -1;
            sm.mask[tid] = first + tid < n ? masks[first + tid] : 0;
        }
        __syncthreads();
        float d[4];
        exact_rows_packed12(X, M, head12, sm, d);
        if (tid < 32 * TILES) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = tile_row + g + 8 * h;
                if (m >= M) continue;
                const Row row(rows, m);
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int c = 2 * t + e;
                    if (sm.id[c] < 0) continue;
                    scores[static_cast<size_t>(first + c) * kScoreRow<MT> + m] =
                        ((sm.mask[c] >> m) & 1u) != 0u ? row.score(d[2 * h + e], rows.vocab_off + sm.id[c]) : kNone;
                }
            }
        }
        __syncthreads();
    }
    prim::pdl_launch_dependents<true>();
}

__global__ void g16_build_packed12_kernel(
    ::ds41::packed_bf16::PackedBf16DeviceView head12, uint8_t* __restrict__ coarse,
    uint8_t* __restrict__ residual, float* __restrict__ bound1, float* __restrict__ bound2
) {
    __shared__ double sm[g16::kBlocks][3];
    const int v = blockIdx.x, b = threadIdx.x, s = b >> 3, j = (b >> 2) & 1, word = b & 3, c = v & 7;
    float w[32], r1[32], r2[32];
    for (int i = 0; i < 32; ++i) {
        const uint16_t raw = ::ds41::packed_bf16::load_packed12_bf16_u16(head12, v, b * 32 + i);
        w[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
    }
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
        const bool ok = isfinite(wn) && isfinite(n1) && isfinite(n2);
        bound1[v] = ok ? g16::row_bound1(wn, n1) : CUDART_INF_F;
        bound2[v] = ok ? g16::row_bound2(wn, n1, n2) : CUDART_INF_F;
    }
}
#endif

// One CTA per row of X. The k-th best of these exact scores is a lower bound of the k-th best score.
// topk = 0 leaves the threshold open, so that every row passes both stages (audit in the benchmark).
__global__ __launch_bounds__(256) void g16_seed_kernel(
    const uint4* __restrict__ X, const uint4* __restrict__ head, Rows rows, const uint64_t* __restrict__ cand, int n_cand,
    unsigned long long* __restrict__ best_lb, float* __restrict__ wire, double* __restrict__ seed_scores, int topk
) {
    extern __shared__ ExactSmem<1> smem[];
    ExactSmem<1>& sm = smem[0];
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

// Raises the own thresholds to the maximum over the RANKS ranks of the cluster. One thread per row of X.
template <int RANKS>
__global__ void g16_merge_kernel(const float* __restrict__ gathered, unsigned long long* __restrict__ best_lb, int M) {
    prim::pdl_wait<true>();
    const int m = threadIdx.x;
    if (m < M) {
        const double own = cert::cuda::p17c_ordered_u64_to_f64(best_lb[m]);
        best_lb[m] = cert::cuda::p17c_f64_to_ordered_u64(g16::merge_threshold<RANKS>(own, gathered, M, m));
    }
    prim::pdl_launch_dependents<true>();
}

template <int MT>
__global__ __launch_bounds__(256) void g16_exact_kernel(
    const uint4* __restrict__ X, const uint4* __restrict__ head, Rows rows, const int32_t* __restrict__ ids,
    const RowMask<MT>* __restrict__ masks, const int32_t* __restrict__ n_surv, double* __restrict__ scores, int M
) {
    constexpr int TILES = kTiles<MT>;
    extern __shared__ __align__(16) uint8_t exact_smem[];
    auto& sm = *reinterpret_cast<ExactSmem<TILES>*>(exact_smem);
    prim::pdl_wait<true>();
    const int tid = threadIdx.x, n = *n_surv, g = (TILES == 1 ? tid : tid & 31) >> 2, t = tid & 3;
    const int tile_row = TILES == 1 ? 0 : (tid >> 5) * 16;
    for (int first = blockIdx.x * 8; first < n; first += gridDim.x * 8) {
        if (tid < 8) {
            sm.id[tid]   = first + tid < n ? ids[first + tid] : -1;
            sm.mask[tid] = first + tid < n ? masks[first + tid] : 0;
        }
        __syncthreads();
        float d[4];
        exact_rows(X, M, head, sm, d);
        if (tid < 32 * TILES) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = tile_row + g + 8 * h;
                if (m >= M) continue;
                const Row row(rows, m);
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int c = 2 * t + e;
                    if (sm.id[c] < 0) continue;
                    scores[static_cast<size_t>(first + c) * kScoreRow<MT> + m] =
                        ((sm.mask[c] >> m) & 1u) != 0u ? row.score(d[2 * h + e], rows.vocab_off + sm.id[c]) : kNone;
                }
            }
        }
        __syncthreads();
    }
    prim::pdl_launch_dependents<true>();
}

// Best topk survivors of row m, written with the given stride per row. SCORE_ROW: kScoreRow of the exact kernel. A row of X that lost all its
// candidates to the thresholds of the other ranks reports kNone, which loses their reduction.
template <int SCORE_ROW>
__global__ __launch_bounds__(256) void g16_final_kernel(
    const double* __restrict__ scores, const int32_t* __restrict__ ids, const int32_t* __restrict__ n_surv, Rows rows,
    double* __restrict__ out_s, int32_t* __restrict__ out_id, int topk, int stride, int row_base = 0
) {
    __shared__ Cand sm[8];
    prim::pdl_wait<true>();
    const int m = blockIdx.x, n = *n_surv;
    const bool norm_ok = ds41::numeric_guard::row_norm_ok(rows.x_norms[m]);
    Cand last{CUDART_INF, -1};
    for (int i = 0; i < topk; ++i) {
        last = next_best([&](int j) { return Cand{scores[static_cast<size_t>(j) * SCORE_ROW + m], rows.vocab_off + ids[j]}; }, n, last, sm);
        if (threadIdx.x != 0) continue;
        const bool none = !(last.s > kNone);
        const bool ok   = norm_ok && (none || !ds41::numeric_guard::score_faulted(last.s));
        out_s[m * stride + i]  = ok ? last.s : ds41::numeric_guard::fault_score();
        out_id[m * stride + i] = none ? rows.vocab_off : last.id;
        if (!ok) ds41::router_guard::report_head(row_base + m);
    }
    prim::pdl_launch_dependents<true>();
}

// The best tokens of the wanted rows of a finished pass (ds41_token_list.hpp), one CTA for each. Runs behind the pass and what
// reduces its winners over the ranks: `winners` holds the score and token of the whole cluster. ub1 is still the one of stage 1:
// in a wide pass the scores of the survivors lie on y1, and reach ub1 only with more than half of the vocabulary left.
struct ListSmem {
    ExactSmem<1> exact;
    int32_t ids[token_list::kMaxRead];
    float   logit[token_list::kMaxRead];
    float   more_ub[256];  // one token behind the winner from each thread, the one with the best bound
    int32_t more_id[256];
    int     ahead, bad;
};
static_assert(sizeof(ListSmem) <= 99 * 1024);

template <class... N>
__global__ __launch_bounds__(256) void g16_token_list_kernel(
    const uint4* __restrict__ X, const uint4* __restrict__ head, const float* __restrict__ ub1, Rows rows,
    const DistributedArgmaxCandidate* __restrict__ winners, const int32_t* __restrict__ n_exact, uint64_t wanted,
    token_list::List* __restrict__ out, N... vocab_rows
) {
    using namespace token_list;
    const ShardRows<N...> V{vocab_rows...};
    extern __shared__ __align__(16) uint8_t list_smem[];
    ListSmem& sm = *reinterpret_cast<ListSmem*>(list_smem);
    const int tid = threadIdx.x;
    for (int i = blockIdx.x; i > 0; --i) wanted &= wanted - 1u;
    const int m = __ffsll(static_cast<long long>(wanted)) - 1;
    List& list = out[blockIdx.x];
    const Row row(rows, m);
    const double s = winners[m].score;
    const int n_scores = *n_exact;
    if (row.greedy || ds41::numeric_guard::score_faulted(s) || n_scores < 0 || n_scores > V / 2) {
        if (tid == 0) list.n = list.ok = 0;
        return;
    }
    // Not above the winner's logit / T: the score is one rounded sum of that and the noise, and so is this difference.
    const double g = dev_philox_gumbel_f64(row.seed, row.pos, static_cast<uint32_t>(winners[m].token_id));
    const float least = cert::d2f_rd((s - g) - (fabs(s) + fabs(g)) * 0x1p-50);
    if (tid == 0) sm.ahead = sm.bad = 0;
    __syncthreads();
    float best_ub = -CUDART_INF_F;
    int32_t best_id = -1;
    for (int p = tid; p < V; p += 256) {
        const int v = V.row(p);
        float glb = 0.0f, gub = 0.0f;
        cert::gumbel_bounds_from_bits52(cert::philox_bits52(row.seed, row.pos, static_cast<uint32_t>(rows.vocab_off + v)), glb, gub);
        const float ub = cert::f32_add_ru(ub1[static_cast<size_t>(m) * V + p], -gub); // not below logit / T
        if (!(ub < least)) {
            const int at = atomicAdd(&sm.ahead, 1);
            if (at < kMaxAhead) sm.ids[at] = v;
        } else if (ub > best_ub) {
            best_ub = ub;
            best_id = v;
        }
    }
    sm.more_ub[tid] = best_ub;
    sm.more_id[tid] = best_id;
    __syncthreads();
    const int ahead = sm.ahead;
    if (ahead > kMaxAhead) {
        if (tid == 0) list.n = list.ok = 0;
        return;
    }
    // Fill up to a multiple of 8, with the best of the others.
    const int n = (ahead + kMinMore + 7) & ~7;
    int place = 0;
    for (int j = 0; j < 256; ++j) if (sm.more_ub[j] > best_ub || (sm.more_ub[j] == best_ub && j < tid)) ++place;
    if (ahead + tid < n) sm.ids[ahead + tid] = -1;
    __syncthreads();
    if (best_id >= 0 && ahead + place < n) sm.ids[ahead + place] = best_id;
    __syncthreads();
    for (int first = 0; first < n; first += 8) {
        if (tid < 8) sm.exact.id[tid] = sm.ids[first + tid];
        __syncthreads();
        float d[4];
        exact_rows(X + static_cast<size_t>(m) * kXRow, 1, head, sm.exact, d);
        if (tid < 4) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) sm.logit[first + 2 * tid + e] = d[e];
        }
        __syncthreads();
    }
    // Each token counts the ones in front of it. The ids are all different.
    if (tid < n && sm.ids[tid] >= 0) {
        const float z = sm.logit[tid];
        const int32_t id = sm.ids[tid];
        int rank = 0;
        for (int j = 0; j < n; ++j) if (sm.ids[j] >= 0 && (sm.logit[j] > z || (sm.logit[j] == z && sm.ids[j] < id))) ++rank;
        if (!isfinite(z)) sm.bad = 1;
        else if (rank < kSize) { list.logit[rank] = z; list.id[rank] = rows.vocab_off + id; }
    }
    __syncthreads();
    if (tid == 0) {
        int all = 0;
        for (int j = 0; j < n; ++j) all += sm.ids[j] >= 0;
        list.n  = min(all, kSize);
        list.ok = sm.bad == 0;
    }
}

// -------------------------------------------------------------------------------------- encoder
// One thread per 32 columns, so no two threads write the same word. row_ids: see RowOrder.
__global__ void g16_build_kernel(
    const __nv_bfloat16* __restrict__ head, uint8_t* __restrict__ coarse, uint8_t* __restrict__ residual,
    float* __restrict__ bound1, float* __restrict__ bound2, const int32_t* __restrict__ row_ids = nullptr
) {
    __shared__ double sm[g16::kBlocks][3];
    const int v = blockIdx.x, b = threadIdx.x, s = b >> 3, j = (b >> 2) & 1, word = b & 3, c = v & 7;
    float w[32], r1[32], r2[32];
    for (int i = 0; i < 32; ++i) w[i] = __bfloat162float(head[static_cast<size_t>(row_ids ? row_ids[v] : v) * K + b * 32 + i]);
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
#if defined(DS41_PACKED_BF16_HPP_INCLUDED)
    ::ds41::packed_bf16::PackedBf16DeviceView head_packed12{}; // Optional 12-bit packed BF16 (0 impact when null!)
#endif
    LmHeadG16View planes{};               // planes.vocab_local is V
    int ranks = g16::kRanks;              // cluster size, for the threshold exchange: 4, 3 or 2

    float* x_norms = nullptr;             // [M]
    unsigned long long *best_lb = nullptr, *seed_v = nullptr; // [M]
    int32_t* n_surv = nullptr;            // [M], at least 3
    float *y1 = nullptr, *ub1 = nullptr;  // [M, V]
    uint64_t* cand = nullptr;             // [M, scan warps]
    double* scores = nullptr;             // [V, kScoreRow]
    int32_t *ids1 = nullptr, *ids2 = nullptr; // [V]
    void *masks1 = nullptr, *masks2 = nullptr; // RowMask [V]
    float *wire = nullptr, *gathered = nullptr; // [M], [ranks, M]
    double* out_s = nullptr;              // [M, out_stride]
    int32_t* out_id = nullptr;
    int out_stride = 1;
    int row_base = 0;                     // Batch-global row offset for multi-part fault diagnostics
    double* seed_scores = nullptr;        // [M, 8], optional
    float* y2 = nullptr;                  // [M, V], optional

    int sms = 48, scan_warps = 16;
    cudaStream_t stream = nullptr;

    // Places the intermediate results of a pass of M rows. Sizes: g16::buffers_fit. Set planes first.
    void bind_scratch(void* scratch, int32_t* survivors, int M) {
        const int V = planes.vocab_local;
        const auto place = [](auto*& p, void* base, size_t offset) {
            p = reinterpret_cast<std::decay_t<decltype(p)>>(static_cast<uint8_t*>(base) + offset);
        };
        if (M > g16::kMaxRows) {
            const g16::WideLayout at = g16::wide_layout(V, sms);
            place(scores, scratch, at.scores);
            place(y1, scratch, at.y1);
            place(ub1, scratch, at.ub1);
            place(cand, survivors, at.cand);
            place(ids1, survivors, at.ids1);
            place(ids2, survivors, at.ids2);
            place(masks1, survivors, at.masks1);
            place(masks2, survivors, at.masks2);
            return;
        }
        const g16::ScratchLayout at = g16::scratch_layout(V, sms);
        place(scores, scratch, at.scores);
        place(cand, scratch, at.cand);
        place(y1, scratch, at.y1);
        place(ub1, scratch, at.ub1);
        ids1 = survivors; masks1 = ids1 + V; ids2 = ids1 + 2 * V; masks2 = ids1 + 3 * V;
    }
    Rows rows() const { return {x_norms, seeds, pos, temps, planes.vocab_offset}; }
    const uint4* x4() const { return reinterpret_cast<const uint4*>(x); }
    const uint4* head4() const { return reinterpret_cast<const uint4*>(head); }
};

template <class... N>
using ScanKernel = void (*)(const uint4*, const uint8_t*, const float*, Rows, float*, float*, uint64_t*, int, N...);
template <int MT, class... N>
inline ScanKernel<N...> scan_kernel(int warps) {
    if constexpr (MT > 16) return g16_stage1_kernel<MT, 16, 2, N...>; // see scan_warps_for
    else switch (warps) {
        case 24: return g16_stage1_kernel<MT, 24, 2, N...>;
        case 8:  return g16_stage1_kernel<MT, 8, 5, N...>;
        default: return g16_stage1_kernel<MT, 16, 2, N...>;
    }
}
// Wide passes always use 16 warps: 24 leave too few registers for four tiles, 8 too few loads in flight.
template <int MT> constexpr int scan_warps_for(int warps) { return MT > 16 ? 16 : warps; }

template <class... N>
inline cudaError_t configure_shard(int max_rows) {
    cudaError_t first = cudaSuccess;
    const auto set = [&](auto* kernel, size_t bytes) {
        const cudaError_t st = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
        if (first == cudaSuccess) first = st;
    };
    for (int warps : {8, 16, 24}) {
        set(scan_kernel<8, N...>(warps), kXSmem<8>); set(scan_kernel<16, N...>(warps), kXSmem<16>);
        if constexpr (sizeof...(N) != 0) { set(scan_kernel<8, RowOrder>(warps), kXSmem<8>); set(scan_kernel<16, RowOrder>(warps), kXSmem<16>); }
    }
    set(g16_stage2_kernel<8, N...>, kXSmem<8>);
    set(g16_stage2_kernel<16, N...>, kXSmem<16>);
    if constexpr (sizeof...(N) != 0) { set(g16_stage2_kernel<8, RowOrder>, kXSmem<8>); set(g16_stage2_kernel<16, RowOrder>, kXSmem<16>); }
    set(g16_seed_kernel, sizeof(ExactSmem<1>));
    set(g16_token_list_kernel<N...>, sizeof(ListSmem));
    if constexpr (sizeof...(N) != 0) set(g16_token_list_kernel<RowOrder>, sizeof(ListSmem));
    set(g16_exact_kernel<16>, sizeof(ExactSmem<1>));
#if defined(DS41_PACKED_BF16_HPP_INCLUDED)
    set(g16_seed_packed12_kernel, sizeof(ExactSmem<1>));
    set(g16_exact_packed12_kernel<16>, sizeof(ExactSmem<1>));
#endif
    const auto wide = [&](auto rows) {
        constexpr int MT = decltype(rows)::value;
        set(scan_kernel<MT, N...>(16), kXSmem<MT>);
        set(g16_stage2_kernel<MT, N...>, kXSmem<MT>);
        if constexpr (sizeof...(N) != 0) { set(scan_kernel<MT, RowOrder>(16), kXSmem<MT>); set(g16_stage2_kernel<MT, RowOrder>, kXSmem<MT>); }
        set(g16_exact_kernel<MT>, sizeof(ExactSmem<kTiles<MT>>));
#if defined(DS41_PACKED_BF16_HPP_INCLUDED)
        set(g16_exact_packed12_kernel<MT>, sizeof(ExactSmem<kTiles<MT>>));
#endif
    };
    if (max_rows > 16) wide(std::integral_constant<int, 32>{});
    if (max_rows > 32) wide(std::integral_constant<int, 48>{});
    if (max_rows > 48) wide(std::integral_constant<int, 64>{});
    return first;
}
// Once per process and shard size, before the first launch or capture.
inline cudaError_t configure(int max_rows = g16::kMaxRows, int vocab_rows = g16::kVocabLocal) {
    return vocab_rows == g16::kVocabLocal ? configure_shard<>(max_rows) : configure_shard<int>(max_rows);
}

template <class... E, class... A>
inline cudaError_t pdl(cudaStream_t stream, int grid, int threads, size_t smem, void (*kernel)(E...), A&&... args) {
    return ds41::pdl_epilogue::launch_pdl_kernel<true>(dim3(grid), dim3(threads), smem, stream, kernel, std::forward<A>(args)...);
}

#define DS41_G16_TRY(call) do { const cudaError_t st_ = (call); if (st_ != cudaSuccess) return st_; } while (0)

enum class Upto { kScan, kSeeds, kStage2, kAll };

template <int MT, class Exchange, class... N>
inline cudaError_t launch_rows(const Pass& p, int M, int topk, Exchange&& exchange, Upto upto, N... vocab_rows) {
    constexpr bool WIDE = MT > 16;
    const int V = p.planes.vocab_local;
    using Mask = RowMask<MT>;
    auto *masks1 = static_cast<Mask*>(p.masks1), *masks2 = static_cast<Mask*>(p.masks2);
    const int warps = scan_warps_for<MT>(p.scan_warps);
    DS41_G16_TRY(pdl(p.stream, M, 256, 0, rt_cert_int8_xnorm_init_kernel<true>, p.x, p.x_norms, p.best_lb, p.seed_v, p.n_surv, M, K));
    const auto scan = [&](auto... rows_of_planes) {
        return pdl(p.stream, p.sms, warps * 32, kXSmem<MT>, scan_kernel<MT, decltype(rows_of_planes)...>(warps), p.x4(), p.planes.coarse,
                   p.planes.bound1, p.rows(), p.y1, p.ub1, p.cand, M, rows_of_planes...);
    };
    const auto by_order = [&](const auto& kernel) { // with the rows of the planes in their own or in the given order
        if constexpr (sizeof...(N) != 0) if (p.planes.row_ids) return kernel(RowOrder{V, p.planes.row_ids});
        return kernel(vocab_rows...);
    };
    DS41_G16_TRY(by_order(scan));
    if (upto == Upto::kScan) return cudaSuccess;
#if defined(DS41_PACKED_BF16_HPP_INCLUDED)
    if (p.head_packed12.valid()) {
        DS41_G16_TRY(pdl(p.stream, M, 256, sizeof(ExactSmem<1>), g16_seed_packed12_kernel, p.x4(), p.head_packed12,
                         p.rows(), p.cand, p.sms * warps, p.best_lb, p.wire, p.seed_scores, topk));
    } else
#endif
    {
        DS41_G16_TRY(pdl(p.stream, M, 256, sizeof(ExactSmem<1>), g16_seed_kernel, p.x4(), p.head4(), p.rows(), p.cand,
                         p.sms * warps, p.best_lb, p.wire, p.seed_scores, topk));
    }
    if (upto == Upto::kSeeds) return cudaSuccess;
    if constexpr (!std::is_same_v<std::decay_t<Exchange>, std::nullptr_t>) {
        if (!exchange(static_cast<const float*>(p.wire), p.gathered, g16::threshold_bytes(M))) return cudaErrorUnknown;
        auto* merge_fn = p.ranks == 2 ? g16_merge_kernel<2> : (p.ranks == 3 ? g16_merge_kernel<3> : g16_merge_kernel<4>);
        DS41_G16_TRY(pdl(p.stream, 1, WIDE ? g16::kMaxWideRows : g16::kMaxRows, 0, merge_fn,
                         p.gathered, p.best_lb, M));
    }
    if constexpr (WIDE) {
        DS41_G16_TRY(pdl(p.stream, (V + 255) / 256, 256, 0, g16_filter_wide_kernel<N...>, p.ub1, p.best_lb, p.ids1, masks1, p.n_surv, M,
                         vocab_rows...));
    } else {
        DS41_G16_TRY(pdl(p.stream, (V + 255) / 256, 256, 0, cert::cuda::p17c_cert_filter_f32_m16_kernel<true>, p.ub1, p.best_lb, p.ids1,
                         masks1, p.n_surv, M, V, V));
    }
    DS41_G16_TRY(by_order([&](auto... rows_of_planes) {
        return pdl(p.stream, p.sms, 512, kXSmem<MT>, g16_stage2_kernel<MT, decltype(rows_of_planes)...>, p.x4(), p.planes.residual,
                   p.planes.bound2, p.rows(), p.y1, p.best_lb, p.ids1, masks1, p.n_surv, p.ids2, masks2, p.y2, M, rows_of_planes...);
    }));
    if (upto == Upto::kStage2) return cudaSuccess;
    // Exact scores of the survivors, then the best topk of them.
    constexpr int ET = WIDE ? MT : 16;
#if defined(DS41_PACKED_BF16_HPP_INCLUDED)
    if (p.head_packed12.valid()) {
        DS41_G16_TRY(pdl(p.stream, p.sms, 256, sizeof(ExactSmem<kTiles<ET>>), g16_exact_packed12_kernel<ET>, p.x4(),
                         p.head_packed12, p.rows(), p.ids2, masks2, p.n_surv + 1, p.scores, M));
    } else
#endif
    {
        DS41_G16_TRY(pdl(p.stream, p.sms, 256, sizeof(ExactSmem<kTiles<ET>>), g16_exact_kernel<ET>, p.x4(), p.head4(),
                         p.rows(), p.ids2, masks2, p.n_surv + 1, p.scores, M));
    }
    if (topk == 0) return cudaSuccess;
    return pdl(p.stream, M, 256, 0, g16_final_kernel<kScoreRow<MT>>, p.scores, p.ids2, p.n_surv + 1, p.rows(), p.out_s, p.out_id, topk,
               p.out_stride, p.row_base);
}

template <class Exchange, class... N>
inline cudaError_t launch_shard(const Pass& p, int M, int topk, Exchange&& exchange, Upto upto, N... vocab_rows) {
    if (M <= 8)  return launch_rows<8>(p, M, topk, exchange, upto, vocab_rows...);
    if (M <= 16) return launch_rows<16>(p, M, topk, exchange, upto, vocab_rows...);
    if (M <= 32) return launch_rows<32>(p, M, topk, exchange, upto, vocab_rows...);
    if (M <= 48) return launch_rows<48>(p, M, topk, exchange, upto, vocab_rows...);
    return launch_rows<64>(p, M, topk, exchange, upto, vocab_rows...);
}

// The lists of the wanted rows of the pass `p`, which is over: its M <= 64 rows were one launch. `out`: one per wanted row.
inline cudaError_t launch_lists(const Pass& p, uint64_t wanted, const DistributedArgmaxCandidate* winners, token_list::List* out) {
    const int V = p.planes.vocab_local, n = __builtin_popcountll(wanted);
    if (n == 0 || !p.planes.valid() || !p.head || (V == g16::kVocabLocal && p.planes.row_ids)) return cudaErrorInvalidValue;
    const auto run = [&](auto... rows_of_planes) {
        // Not a member of the PDL chain: the winners must be final.
        return ds41::pdl_epilogue::launch_pdl_kernel<false>(dim3(n), dim3(256), sizeof(ListSmem), p.stream,
                   g16_token_list_kernel<decltype(rows_of_planes)...>, p.x4(), p.head4(), static_cast<const float*>(p.ub1), p.rows(),
                   winners, static_cast<const int32_t*>(p.n_surv + 1), wanted, out, rows_of_planes...);
    };
    if (V == g16::kVocabLocal) return run();
    return p.planes.row_ids ? run(RowOrder{V, p.planes.row_ids}) : run(V);
}

// exchange(own, all_ranks, bytes_per_rank) -> bool gathers the thresholds of p.ranks ranks in the stream, nullptr
// keeps the own ones. A failed exchange returns cudaErrorUnknown; the caller knows its own transport.
template <class Exchange>
inline cudaError_t launch(const Pass& p, int M, int topk, Exchange&& exchange, Upto upto = Upto::kAll) {
    if (M < 1 || M > g16::kMaxWideRows || topk < 0 || topk > g16::kMaxTopK || !p.planes.valid()) return cudaErrorInvalidValue;
    if (!std::is_same_v<std::decay_t<Exchange>, std::nullptr_t> && p.ranks != 4 && p.ranks != 3 && p.ranks != 2) return cudaErrorInvalidValue;
    const int V = p.planes.vocab_local;
    if (V == g16::kVocabLocal && p.planes.row_ids != nullptr) return cudaErrorInvalidValue; // its kernels do not know the order
    return V == g16::kVocabLocal ? launch_shard(p, M, topk, exchange, upto) : launch_shard(p, M, topk, exchange, upto, V);
}
#undef DS41_G16_TRY

} // namespace g16rt
