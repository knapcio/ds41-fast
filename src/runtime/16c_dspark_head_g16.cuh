// DSpark proposal head on the coarse plane of the g16 target head (DS41_DSPARK_HEAD_G16).
// Idea, policy and limits: include/ds41_dspark_head_g16.hpp. Codec: include/ds41_lmhead_g16.hpp.
// tests/test_dspark_prep_g16_gpu.cu checks and times exactly these kernels.
//
//   g16d_scan_kernel / g16d_scan_wide_kernel   Y[m, v] = x_m . A1_v for the whole vocabulary
//   g16d_select_kernel                         ids of the best tokens, one CTA per draft row
//   g16d_refine_gemv_kernel (up to 8 rows)     Y[m, id] = INT8 logit, bits of dspark_int8_head_gemv_kernel
//   g16d_refine_tc_kernel   (above)            the same with the bits of dspark_int8_head_mma_kernel
//
// Fixed addresses and grids, no host round trip: every launch may be captured in a CUDA graph.
namespace g16d {

namespace g16 = ds41::lmhead_g16;
namespace dg  = ds41::dspark_g16;
using g16rt::Chunk;
using g16rt::ShardRows;

constexpr int K = g16::kHidden, V = g16::kVocabLocal, kXRow = K / 8; // default four-rank shard; non-default shards pass ShardRows<int>

// ---------------------------------------------------------------------------------------- scan
template <int MT, class... N>
__global__ __launch_bounds__(dg::kScanWarps * 32, 1) void g16d_scan_kernel(
    const uint4* __restrict__ X, const uint8_t* __restrict__ coarse, float* __restrict__ Y, int M, N... vocab_rows
) {
    const ShardRows<N...> V_rows{vocab_rows...};
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    g16rt::scan_groups<MT, 2, false>(g16rt::CoarsePlane{coarse}, X, M, V_rows / g16::kTileRows, [&](int tile, const float (&d)[1][4]) {
        #pragma unroll
        for (int h = 0; h < MT / 8; ++h) {
            const int m = g + 8 * h;
            if (m >= M) continue;
            float* y = Y + static_cast<size_t>(m) * V_rows + tile * g16::kTileRows + 2 * t;
            y[0] = d[0][2 * h];
            y[1] = d[0][2 * h + 1];
        }
    });
    prim::pdl_launch_dependents<true>();
}

// 16 k16 steps of one warp: TILES x 16 rows of X times 8 columns of W. Each weight is decoded once.
template <int TILES>
__device__ __forceinline__ void mma_chunk_wide(const Chunk& q, const uint32_t* xf, float (&d)[TILES][4]) {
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
            const uint32_t b0 = g16rt::mul_bf16x2(p[2 * e], s), b1 = g16rt::mul_bf16x2(p[2 * e + 1], s);
            #pragma unroll
            for (int k = 0; k < TILES; ++k) {
                const uint4 a = *reinterpret_cast<const uint4*>(xf + (step * TILES + k) * 128);
                dspark_int8::mma_m16n8k16_bf16(d[k][0], d[k][1], d[k][2], d[k][3], a.x, a.y, a.z, a.w, b0, b1);
            }
        }
    }
}

// More than 16 rows of X. As scan_groups: every warp streams its own tiles of 8 vocabulary rows with
// two chunks in flight, one CTA fills an SM. X does not fit into shared memory, so all warps go through
// its parts of 1,024 or 512 columns (wide_parts) together. The products do not depend on MT.
template <int MT, class... N>
__global__ __launch_bounds__(dg::kScanWarps * 32, 1) void g16d_scan_wide_kernel(
    const uint4* __restrict__ X, const uint8_t* __restrict__ coarse, float* __restrict__ Y, int M, N... vocab_rows
) {
    const ShardRows<N...> V_rows{vocab_rows...};
    constexpr int TILES = MT / 16, PARTS = dg::wide_parts(MT), CHUNKS = g16::kSupers / PARTS, DEPTH = 2;
    constexpr int PER_ROW = kXRow / PARTS;
    const int groups = V_rows / g16::kTileRows;
    constexpr int BURST = 4; // loads of X in flight per thread
    static_assert(MT % 16 == 0 && g16::kSupers % PARTS == 0 && CHUNKS % DEPTH == 0);
    static_assert(dg::scan_smem(MT) == static_cast<size_t>(CHUNKS) * 16 * TILES * 32 * 16 && dg::scan_smem(MT) <= dg::kMaxSmem);
    extern __shared__ __align__(16) uint32_t xf[]; // [CHUNKS * 16 steps][TILES][32 lanes][4]
    const int tid = threadIdx.x, lane = tid & 31, c = lane >> 2, t = lane & 3, threads = blockDim.x;
    const int stride = dg::kScanWarps * gridDim.x;
    const uint64_t pol = prim::evict_first_pol();

    g16rt::CoarsePlane plane{coarse};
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

    auto load_x = [&](int part) {
        const int n = M * PER_ROW;
        for (int i = tid; i < n; i += BURST * threads) {
            uint4 v[BURST];
            #pragma unroll
            for (int b = 0; b < BURST; ++b) {
                const int j = i + b * threads;
                if (j < n) v[b] = __ldg(X + (j / PER_ROW) * kXRow + part * PER_ROW + j % PER_ROW);
            }
            #pragma unroll
            for (int b = 0; b < BURST; ++b) {
                const int j = i + b * threads;
                if (j >= n) break;
                const int m = j / PER_ROW, col = j % PER_ROW;
                uint32_t* dst = xf + g16::xfrag_index(4, m & 15, (col >> 1) * TILES + (m >> 4), col & 1, 0);
                dst[0] = v[b].x; dst[4] = v[b].y; dst[8] = v[b].z; dst[12] = v[b].w;
            }
        }
    };
    load_x(0);
    __syncthreads();

    const int rounds = (groups + stride - 1) / stride;
    for (int r = 0; r < rounds; ++r, group += stride) {
        const bool active = group < groups;
        float d[TILES][4] = {};
        for (int part = 0; part < PARTS; ++part) {
            if (r + part > 0) { __syncthreads(); load_x(part); __syncthreads(); }
            if (!active) continue;
            for (int s = 0; s < CHUNKS; s += DEPTH) {
                #pragma unroll
                for (int i = 0; i < DEPTH; ++i) {
                    mma_chunk_wide<TILES>(q[i], xf + (s + i) * 16 * TILES * 128 + lane * 4, d);
                    fetch(q[i]);
                }
            }
        }
        if (!active) continue;
        #pragma unroll
        for (int k = 0; k < TILES; ++k) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = 16 * k + 8 * h + c;
                if (m >= M) continue;
                float* y = Y + static_cast<size_t>(m) * V_rows + group * g16::kTileRows + 2 * t;
                y[0] = d[k][2 * h];
                y[1] = d[k][2 * h + 1];
            }
        }
    }
    prim::pdl_launch_dependents<true>();
}

// ----------------------------------------------------------------------------------- selection
struct SelectSmem {
    int hist[dg::kBins];
    float hi[16], lo[16];
    int n, cut;
};
static_assert(sizeof(SelectSmem) <= 48 * 1024); // static: the limit without opt-in

// One CTA per draft row. Writes cap ids, the chosen ones first (in no particular order), then -1.
// Rows without a finite spread of scores and non-finite scores are left as the scan wrote them.
template <class... N>
__global__ __launch_bounds__(512) void g16d_select_kernel(
    const float* __restrict__ Y, int32_t* __restrict__ cand, int cap, N... vocab_rows
) {
    const ShardRows<N...> V_rows{vocab_rows...};
    __shared__ SelectSmem sm;
    prim::pdl_wait<true>();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, m = blockIdx.x;
    const float* y = Y + static_cast<size_t>(m) * V_rows;
    for (int b = tid; b < dg::kBins; b += 512) sm.hist[b] = 0;
    if (tid == 0) sm.n = 0;

    const auto each = [&](auto&& use) { // eight loads in flight
        for (int v = tid; v < V_rows; v += 8 * 512) {
            float f[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) f[j] = v + j * 512 < V_rows ? y[v + j * 512] : CUDART_NAN_F;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (isfinite(f[j])) use(v + j * 512, f[j]);
        }
    };

    float hi = -CUDART_INF_F, lo = CUDART_INF_F;
    each([&](int, float f) { hi = fmaxf(hi, f); lo = fminf(lo, f); });
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, off));
        lo = fminf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, off));
    }
    if (lane == 0) { sm.hi[warp] = hi; sm.lo[warp] = lo; }
    __syncthreads();
    #pragma unroll
    for (int w = 0; w < 16; ++w) { hi = fmaxf(hi, sm.hi[w]); lo = fminf(lo, sm.lo[w]); }
    const float scale = dg::bin_scale(hi, lo);

    each([&](int, float f) { atomicAdd(&sm.hist[dg::bin_of(f, hi, scale)], 1); });
    __syncthreads();
    if (warp == 0) { // leading_bins(), 32 bins per step
        int sum = 0, cut = dg::kBins;
        for (int b = 0; b < dg::kBins; b += 32) {
            int p = sm.hist[b + lane];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int below = __shfl_up_sync(0xFFFFFFFFu, p, off);
                if (lane >= off) p += below;
            }
            const uint32_t over = __ballot_sync(0xFFFFFFFFu, sum + p > cap);
            if (over != 0u) { cut = b + __ffs(over) - 1; break; }
            sum += __shfl_sync(0xFFFFFFFFu, p, 31);
        }
        if (lane == 0) sm.cut = cut;
    }
    __syncthreads();

    const int cut = sm.cut;
    int32_t* out = cand + static_cast<size_t>(m) * cap;
    each([&](int v, float f) { if (dg::bin_of(f, hi, scale) < cut) out[atomicAdd(&sm.n, 1)] = v; });
    __syncthreads();
    for (int i = tid; i < cap; i += 512) if (i >= sm.n) out[i] = -1;
    prim::pdl_launch_dependents<true>();
}

// ------------------------------------------------------------------------------------- refine
// Where the refinement gets the INT8 weights of a token from. Packed7 stores them, HeadBf16 makes them again from
// head.weight and the row scales. Both give the same bytes. One warp reads a token in ten tiles of 512 columns:
// token_meta() once, from kMetaLanes lanes, tile_meta() per tile on every lane, tile_lane() the 16 weights of a lane.
using HeadBf16 = const uint4*; // [V_local, kXRow]
template <class Weights> constexpr int kMetaLanes = 10;
template <> constexpr int kMetaLanes<HeadBf16> = 32;

__device__ __forceinline__ p37d::Tile token_meta(const p37d::HeadView& packed, const float*, int id, int lane) {
    return packed.tiles[static_cast<uint32_t>(id) * 10u + lane];
}
__device__ __forceinline__ p37d::Tile tile_meta(const p37d::Tile& meta, int tile) {
    return {__shfl_sync(0xFFFFFFFFu, meta.mask, tile), __shfl_sync(0xFFFFFFFFu, meta.offset, tile)};
}
__device__ __forceinline__ uint4 tile_lane(const p37d::HeadView& packed, int id, int tile, int lane, const p37d::Tile& at) {
    const auto w = p37d::decode_lane<7>(packed, static_cast<uint32_t>(id) * 10u + tile, lane, at);
    return make_uint4(w.x, w.y, w.z, w.w);
}

__device__ __forceinline__ float token_meta(HeadBf16, const float* row_scale, int id, int) {
    return dg::int8_inv_scale(row_scale[id]);
}
__device__ __forceinline__ float tile_meta(float inv_scale, int) { return inv_scale; }
__device__ __forceinline__ uint4 tile_lane(HeadBf16 head, int id, int tile, int lane, float inv_scale) {
    const uint4* w = head + static_cast<size_t>(id) * kXRow + (tile * 32 + lane) * 2;
    const uint4 a = __ldg(w), b = __ldg(w + 1);
    return make_uint4(dg::int8x4_from_bf16(a.x, a.y, inv_scale), dg::int8x4_from_bf16(a.z, a.w, inv_scale),
                      dg::int8x4_from_bf16(b.x, b.y, inv_scale), dg::int8x4_from_bf16(b.z, b.w, inv_scale));
}

// Up to 8 draft rows. One warp per token: loads, order of additions and shuffle tree of the stock
// Packed7 GEMV, so the FP32 result has the same bits.
template <class Weights, class... N>
__global__ __launch_bounds__(128, 6) void g16d_refine_gemv_kernel(
    const __nv_bfloat16* __restrict__ X, const float* __restrict__ row_scale, Weights weights,
    const int32_t* __restrict__ cand, float* __restrict__ Y, int cap, N... vocab_rows
) {
    const ShardRows<N...> V_rows{vocab_rows...};
    prim::pdl_wait<true>();
    const int lane = threadIdx.x, m = blockIdx.y;
    const int id = cand[static_cast<size_t>(m) * cap + blockIdx.x * 4 + threadIdx.y];
    if (id < 0) return;
    const uint4* x = reinterpret_cast<const uint4*>(X) + static_cast<size_t>(m) * kXRow;
    const auto meta = token_meta(weights, row_scale, id, lane < kMetaLanes<Weights> ? lane : 0);
    float acc[1] = {0.0f};
    #pragma unroll 2
    for (int tile = 0; tile < 10; ++tile) {
        const uint4 w = tile_lane(weights, id, tile, lane, tile_meta(meta, tile));
        const int col8 = (tile * 32 + lane) * 2;
        dspark_int8::head_dot8<1, true>(acc, x, kXRow, col8, w.x, w.y, 1.0f, 1);
        dspark_int8::head_dot8<1, true>(acc, x, kXRow, col8 + 1, w.z, w.w, 1.0f, 1);
    }
    float v = acc[0];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) Y[static_cast<size_t>(m) * V_rows + id] = v * row_scale[id];
}

struct RefineSmem {
    uint4 w[32][2][8];     // one 512-column tile: [k16 step][half][token], BF16
    uint32_t x[K / 2];     // the draft row, BF16 pairs
    int32_t id[8];
};
static_assert(sizeof(RefineSmem) <= 48 * 1024);

// More than 8 draft rows. One CTA per draft row and 8 tokens. Warp 0 runs the k16 steps in ascending
// order from zero with BF16 weights, like the stock tensor-core head, so the bits are the same. The
// draft row is row 0 of the product; the other 15 are zero.
template <class Weights, class... N>
__global__ __launch_bounds__(256) void g16d_refine_tc_kernel(
    const uint4* __restrict__ X, const float* __restrict__ row_scale, Weights weights,
    const int32_t* __restrict__ cand, float* __restrict__ Y, int cap, N... vocab_rows
) {
    const ShardRows<N...> V_rows{vocab_rows...};
    __shared__ __align__(16) RefineSmem sm;
    prim::pdl_wait<true>();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t = lane & 3, m = blockIdx.y;
    const int32_t* ids = cand + static_cast<size_t>(m) * cap + blockIdx.x * 8;
    if (ids[0] < 0) return; // the chosen ids come first
    const int id = ids[warp];
    if (lane == 0) sm.id[warp] = id;
    for (int i = tid; i < kXRow; i += 256) reinterpret_cast<uint4*>(sm.x)[i] = __ldg(X + static_cast<size_t>(m) * kXRow + i);

    decltype(token_meta(weights, row_scale, id, lane)) meta{};
    if (id >= 0 && lane < kMetaLanes<Weights>) meta = token_meta(weights, row_scale, id, lane);
    const auto fetch = [&](int tile) -> uint4 {
        const auto at = tile_meta(meta, tile);
        if (id < 0) return make_uint4(0u, 0u, 0u, 0u);
        return tile_lane(weights, id, tile, lane, at);
    };
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 w = fetch(0);
    for (int tile = 0; tile < 10; ++tile) {
        uint4 lo, hi;
        dspark_int8::unpack_i8x16_to_bf16_u4x2(w, lo, hi);
        sm.w[lane][0][warp] = lo;
        sm.w[lane][1][warp] = hi;
        __syncthreads();
        if (tile < 9) w = fetch(tile + 1);
        if (warp == 0) {
            for (int s = 0; s < 32; ++s) {
                const uint32_t* x = sm.x + (tile * 32 + s) * 8 + t;
                const uint32_t a0 = lane < 4 ? x[0] : 0u, a2 = lane < 4 ? x[4] : 0u;
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(sm.w[s][0])[lane];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(sm.w[s][1])[lane];
                dspark_int8::mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], a0, 0u, a2, 0u, b0, b1);
            }
        }
        __syncthreads();
    }
    if (tid < 4) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int v = sm.id[2 * t + e];
            if (v >= 0) Y[static_cast<size_t>(m) * V_rows + v] = d[e] * row_scale[v];
        }
    }
}

// ------------------------------------------------------------------------------------ launches
template <class... N>
using ScanKernel = void (*)(const uint4*, const uint8_t*, float*, int, N...);
template <class... N>
inline ScanKernel<N...> scan_kernel(int rows) {
    switch (dg::tile_rows(rows)) {
        case 8:  return g16d_scan_kernel<8, N...>;
        case 16: return g16d_scan_kernel<16, N...>;
        case 32: return g16d_scan_wide_kernel<32, N...>;
        case 48: return g16d_scan_wide_kernel<48, N...>;
        default: return g16d_scan_wide_kernel<64, N...>; // kMaxRows = 56
    }
}

template <class... N>
inline cudaError_t configure_shard() {
    for (int rows : {8, 16, 32, 48, dg::kMaxRows}) {
        const cudaError_t st = cudaFuncSetAttribute(scan_kernel<N...>(rows), cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    static_cast<int>(dg::scan_smem(dg::tile_rows(rows))));
        if (st != cudaSuccess) return st;
    }
    return cudaSuccess;
}

// Once per process and shard size, before the first launch or capture.
inline cudaError_t configure(int vocab_rows = V) {
    return vocab_rows == V ? configure_shard<>() : configure_shard<int>();
}

struct Head {
    const uint8_t* coarse = nullptr;   // LmHeadG16View::coarse
    p37d::HeadView packed{};           // exact INT8 weights, 7-bit packing
    const __nv_bfloat16* bf16 = nullptr; // or head.weight itself, with vocab_local set: `packed` is not read then
    const float* row_scale = nullptr;  // scale of the INT8 weights per vocabulary row
    int32_t* cand = nullptr;           // [kCandBytes]
    int vocab_local = 0;               // 0: use packed.rows (32,320 on W=4; 43,104/43,072 on W=3; 64,640 on W=2)
    int sms = 48;

    int effective_vocab() const noexcept {
        return vocab_local > 0 ? vocab_local : static_cast<int>(packed.rows);
    }

    bool valid() const noexcept {
        const int vl = effective_vocab();
        if (coarse == nullptr || row_scale == nullptr || cand == nullptr || !g16::shard_supported(vl)) return false;
        if (bf16 != nullptr) return (reinterpret_cast<uintptr_t>(bf16) & 15u) == 0u;
        return packed.bits == 7 && static_cast<int>(packed.rows) == vl &&
               packed.cols == K && packed.tiles != nullptr && packed.low != nullptr && packed.seventh != nullptr &&
               packed.patches != nullptr;
    }
};

template <class Weights, class... N>
inline cudaError_t launch_refine(
    const Head& h, Weights weights, const __nv_bfloat16* x, float* Y, int rows, cudaStream_t stream, int cap, N... vocab_rows
) {
    using ds41::pdl_epilogue::launch_pdl_kernel;
    if (rows <= dg::kGemvRows) {
        return launch_pdl_kernel<true>(dim3(cap / 4, rows), dim3(32, 4), 0, stream, g16d_refine_gemv_kernel<Weights, N...>,
                                       x, h.row_scale, weights, static_cast<const int32_t*>(h.cand), Y, cap, vocab_rows...);
    }
    return launch_pdl_kernel<true>(dim3(cap / 8, rows), dim3(256), 0, stream, g16d_refine_tc_kernel<Weights, N...>,
                                   reinterpret_cast<const uint4*>(x), h.row_scale, weights,
                                   static_cast<const int32_t*>(h.cand), Y, cap, vocab_rows...);
}

template <class... N>
inline cudaError_t launch_shard(
    const Head& h, const __nv_bfloat16* x, float* Y, int rows, cudaStream_t stream, int cap, N... vocab_rows
) {
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    // The scan is launched the ordinary way: its predecessor belongs to the drafter body.
    scan_kernel<N...>(rows)<<<h.sms, dg::kScanWarps * 32, dg::scan_smem(dg::tile_rows(rows)), stream>>>(
        x4, h.coarse, Y, rows, vocab_rows...);
    cudaError_t st = cudaPeekAtLastError();
    if (st != cudaSuccess || cap == 0) return st;
    using ds41::pdl_epilogue::launch_pdl_kernel;
    st = launch_pdl_kernel<true>(dim3(rows), dim3(512), 0, stream, g16d_select_kernel<N...>,
                                 static_cast<const float*>(Y), h.cand, cap, vocab_rows...);
    if (st != cudaSuccess) return st;
    return h.bf16 != nullptr
        ? launch_refine(h, reinterpret_cast<HeadBf16>(h.bf16), x, Y, rows, stream, cap, vocab_rows...)
        : launch_refine(h, h.packed, x, Y, rows, stream, cap, vocab_rows...);
}

// Y [rows, V_local] in the logits buffer of the drafter. cap < 0: the shipped number of refined tokens,
// 0: scan only (benchmark).
inline cudaError_t launch(const Head& h, const __nv_bfloat16* x, float* Y, int rows, cudaStream_t stream, int cap = -1) {
    if (cap < 0) cap = dg::refine_cap(rows);
    const int vl = h.effective_vocab();
    if (!h.valid() || x == nullptr || Y == nullptr || !dg::can_launch(rows, vl, K) || cap > dg::kMaxCap || cap % 8 != 0 ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0u) return cudaErrorInvalidValue;
    return vl == V ? launch_shard(h, x, Y, rows, stream, cap) : launch_shard(h, x, Y, rows, stream, cap, vl);
}

} // namespace g16d
