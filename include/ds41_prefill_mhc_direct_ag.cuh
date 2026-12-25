#ifndef DS41_PREFILL_MHC_P21B_HOST_GUARD
#define DS41_PREFILL_MHC_P21B_HOST_GUARD
// ============================================================================
// include/ds41_prefill_mhc_direct_ag.cuh — Pass 21B 0-ULP Exact Prefill mHC +
//                                     Zero-Unpack Direct MoE-AG Policy & Kernels
//                                     (Blackwell GB10 sm_121a)
//
// Host-testable policy lives in `namespace ds41::prefill_p21b` (always compiled).
// CUDA kernels are emitted when `DS41_PREFILL_MHC_P21B_DEFINE_KERNELS` is defined
// inside `namespace ds41::runtime { namespace { ... } }` (after `ds41_prefill_mhc_opt.cuh`).
//
// Key GB10 silicon-verified wins (100% 0-ULP bit-exact & BINV=1):
//   1. Zero-Unpack Direct `moe_ag_buf` (`DS41_PREFILL_ZERO_UNPACK=1`):
//        - Eliminates `rt_sp_unpack_moe_ag_kernel` on both A (6.7 ms/20L) and B (8.2 ms/20L).
//        - Eliminates redundant `fp8_sp + sc_sp` write in `mhc_router` on A (~1.0 ms/20L).
//        - `shared_w1w3`, `CSR_ab`, and unified 16K `routed W1W3` read directly from
//          128B-aligned `moe_ag_buf` (`5376 B/row = 5120 FP8 + 160 scale + 24 eids + 24 rw + 48B pad`;
//          Pass 24C: upgrading from 5328B to 5376B eliminates L2 sector split-line loads across
//          `routed W1W3 TMA` and `shared_w1w3` for -6.3 to -11.4 ms/20L net!).
//   2. Pass 21B `rt_mhc_p21b_128t_kernel` (`DS41_PREFILL_MHC_P21B=1`):
//        - Pre-splits raw FP32 `hc_fn` ONCE per layer (`0.032 ms`) into a single reusable
//          2.81 MiB L2-hot scratch buffer shared by microbatches A and B -> eliminates
//          256x redundant per-tile FP32->3xBF16 splits without 236 MiB VRAM overhead!
//        - Separate L2-pinned `x_scratch` (reusing dead `d_q_local_`) even when
//          `write_x_norm == 1` + `x_norm` written with `evict_last` before Router BF16!
//        - Fused Warp-16 Sinkhorn-20 in dead `smA_u4` (eliminates `mb.mix` round-trip
//          and 80 separate `rt_mhc_split_sinkhorn_kernel` launches!).
//        - Coalesced `uint4` FP8 + coalesced `uint4` scale flush (16x fewer scale stores!).
//        - Early 6-stream DRAM load overlap in `skip_h4b` (`mhc_pre`).
//        - Replaces 1/64-rate FP64 in standalone L0/L1/L14 pre-mix with exact 0-ULP
//          `dev_twosum_f32` + persistent grid + fused Sinkhorn (2.1x faster: 1.40 -> 0.69 ms!).
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace ds41::prefill_p21b {

inline constexpr int    kHidden5120            = 5120;
inline constexpr int    kMoeAgLegacyRowBytes   = 5328; // Legacy single-layer/CED packed row (16B aligned)
inline constexpr int    kMoeAgRowBytes         = 5376; // Pass 24C: 5120 FP8 + 160 UE8M0 + 24 eids + 24 rw + 48B pad (42 x 128B L2-line aligned!)
inline constexpr int    kMoeAgScaleOffset      = 5120;
inline constexpr int    kMoeAgEidsOffset       = 5280;
inline constexpr int    kMoeAgRwOffset         = 5304;
inline constexpr size_t kHcFnHiloScratchBytes  = static_cast<size_t>(kHidden5120 / 64) * 2304u * 16u; // 2,949,120 B (2.8125 MiB)

static_assert((kMoeAgRowBytes & 127) == 0, "kMoeAgRowBytes must be 128-byte L2 cache-line aligned");
static_assert((kMoeAgRowBytes & 15) == 0, "kMoeAgRowBytes must be 16-byte aligned for TMA & uint4");
static_assert((kMoeAgScaleOffset & 15) == 0, "kMoeAgScaleOffset must be 16-byte aligned");
static_assert((kMoeAgEidsOffset & 15) == 0, "kMoeAgEidsOffset must be 16-byte aligned");

inline bool parse_p21b_flag(const char* env_val, bool default_on = true) noexcept {
    if (!env_val || env_val[0] == '\0') return default_on;
    return !(env_val[0] == '0' || env_val[0] == 'f' || env_val[0] == 'F' ||
             env_val[0] == 'n' || env_val[0] == 'N');
}

inline bool env_prefill_mhc_p21b() noexcept {
    static const bool s_on = parse_p21b_flag(std::getenv("DS41_PREFILL_MHC_P21B"), true);
    return s_on;
}

// Read-ahead and FP64-light variant of the P21B kernel. Same output bits.
inline bool env_prefill_mhc_pipe() noexcept {
    static const bool s_on = parse_p21b_flag(std::getenv("DS41_PREFILL_MHC_PIPE"), true);
    return s_on;
}

// DS41_PREFILL_MHC_W1: the mHC steps of a prefill chunk if one rank has all rows. A sum of
//   1  P21B with FP32 sublayer outputs and the router of P43B instead of P13E, a Sinkhorn launch and the router;
//   2  layer-major encoder: the FFN input goes straight into the frame of the chunk instead of through a copy;
//   4  layer-major encoder, needs 1: h4 is read twice and written once per layer. The update behind the experts and the
//      one behind the next attention share a pass, and the attention input between them comes from h4 without a store;
//   8  needs 1: the attention writes BF16. P21B would round its FP32 output before the first use.
inline constexpr int kMhcW1P21b = 1, kMhcW1Frame = 2, kMhcW1OnePass = 4, kMhcW1AttnBf16 = 8;
inline constexpr int kMhcW1Default = kMhcW1P21b | kMhcW1Frame | kMhcW1OnePass | kMhcW1AttnBf16;
inline constexpr int kMhcW1MinRows = 1024;

inline constexpr int parse_mhc_w1(const char* v) noexcept {
    if (!v || v[0] == '\0') return kMhcW1Default;
    int m = 0;
    for (; *v >= '0' && *v <= '9' && m < 16; ++v) m = m * 10 + (*v - '0');
    if (*v != '\0' || m > 15) return 0; // a malformed value never enables a path
    return (m & kMhcW1P21b) ? m : (m & kMhcW1Frame);
}

inline int env_prefill_mhc_w1() noexcept {
    static const int s_mask = parse_mhc_w1(std::getenv("DS41_PREFILL_MHC_W1"));
    return s_mask;
}

inline bool env_prefill_zero_unpack() noexcept {
    static const bool s_on = parse_p21b_flag(std::getenv("DS41_PREFILL_ZERO_UNPACK"), true);
    return s_on;
}

inline bool env_prefill_mode1_zero_unpack() noexcept {
    return parse_p21b_flag(std::getenv("DS41_PREFILL_MODE1_ZERO_UNPACK"), true);
}

inline constexpr int mhc_p21b_grid(int M, int sm_count = 48, int write_x_norm = 1) noexcept {
    const int full = (M + 15) / 16;
    if (full <= 0) return 1;
    const int cap = (write_x_norm == 0 && M >= 3072) ? sm_count : (sm_count * 2);
    if (full <= cap) return full;
    const int waves = (full + cap - 1) / cap;
    return (full + waves - 1) / waves;
}

inline constexpr size_t mhc_p21b_x_scratch_bytes(int grid, int H) noexcept {
    if (grid <= 0 || H <= 0) return 0u;
    return static_cast<size_t>(grid) * 16u * static_cast<size_t>(H) * 2u; // BF16
}

// Whether `have` bytes are enough for that scratch. If not, the kernel gets none and works in its x_norm output.
inline constexpr bool mhc_p21b_x_scratch_fits(size_t have, int grid, int H) noexcept {
    return grid > 0 && H > 0 && have >= mhc_p21b_x_scratch_bytes(grid, H);
}

inline constexpr bool should_use_mhc_p21b(
    bool enabled,
    int M,
    int H,
    bool has_hilo_or_scratch,
    bool norm_is_bf16
) noexcept {
    return enabled && (M > 0) && (H == kHidden5120) && has_hilo_or_scratch && norm_is_bf16;
}

inline constexpr bool should_use_zero_unpack(
    bool enabled,
    bool direct_moe_ag,
    bool is_hybrid_16k,
    bool w1w3_direct_ok,
    bool shared_strided_ok,
    int Ma,
    int Mb,
    int H,
    uintptr_t ag_a_ptr,
    uintptr_t ag_b_ptr,
    bool mode1_enabled = false,
    bool packed_csr_ok = true
) noexcept {
    // The aligned A half has no padding. Only the last rank's part of B may have unused wire rows, which the
    // packed CSR excludes via Mb * kTopK. With three ranks A is a multiple of 384 and B has at least 1024 rows.
    const bool mode1 = mode1_enabled && Ma + Mb >= 3584 && Ma + Mb <= 8192 &&
                       (Ma % 4 == 0) && 3 * ((Mb + 3) / 4) <= Mb;
    return enabled && direct_moe_ag && (is_hybrid_16k || mode1) &&
           packed_csr_ok && w1w3_direct_ok && shared_strided_ok &&
           (Ma > 0) && (Mb > 0) && (H == kHidden5120) &&
           (ag_a_ptr != 0u) && (ag_b_ptr != 0u) &&
           (((ag_a_ptr | ag_b_ptr) & 15u) == 0u);
}

inline constexpr int compute_zero_unpack_row_offset_bytes(int row) noexcept {
    return row * kMoeAgRowBytes;
}

} // namespace ds41::prefill_p21b
#endif // DS41_PREFILL_MHC_P21B_HOST_GUARD

// ============================================================================
// CUDA Kernels — included inside `namespace ds41::runtime { namespace { ... } }`
// when `DS41_PREFILL_MHC_P21B_DEFINE_KERNELS` is defined!
// ============================================================================
#if defined(__CUDACC__) && defined(DS41_PREFILL_MHC_P21B_DEFINE_KERNELS) && !defined(DS41_PREFILL_MHC_P21B_KERNELS_GUARD)
#define DS41_PREFILL_MHC_P21B_KERNELS_GUARD

// Pre-split raw FP32 `hc_fn[24, 4*H]` -> 3xBF16 XOR-swizzled `[H/64, 4, 3, 24, 64]`
// into a single reusable 2.81 MiB L2-hot scratch buffer (0.032 ms ONCE per layer for A & B!).
// 0-ULP bit-identical to `dev_mhc_split_pair3_f32` / `rt_split_pack_hc_fn_f32_kernel`.
__global__ void rt_mhc_presplit_hc_fn_f32_p21b_kernel(
    const float* __restrict__ hc_fn,
    uint4* __restrict__ out_hilo,
    int H
) {
    const int d_blk   = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x); // 256 threads -> 6 iters = 1536 float4s/d_blk
    const int H4      = 4 * H;
    const int col_blk = d_blk << 6;
    uint4* dst_blk    = out_hilo + static_cast<size_t>(d_blk) * 2304u;
    const uint64_t el = dev_evict_last_pol();
    #pragma unroll
    for (int u = 0; u < 6; ++u) {
        const int idx   = u * 256 + tid;
        const int nr    = idx >> 6;
        const int r     = (idx >> 4) & 3;
        const int idx4  = idx & 15;
        const int c8    = idx4 >> 1;
        const int half  = idx4 & 1;
        const int swz_c = c8 ^ (nr & 7);
        const float4 f  = __ldg(reinterpret_cast<const float4*>(
            hc_fn + static_cast<size_t>(nr) * H4 + r * H + col_blk + (idx4 << 2)));
        uint32_t hi0, mid0, lo0, hi1, mid1, lo1;
        dev_mhc_split_pair3_f32(f.x, f.y, hi0, mid0, lo0);
        dev_mhc_split_pair3_f32(f.z, f.w, hi1, mid1, lo1);
        const int base_r = r * (3 * 24 * 8) + nr * 8 + swz_c;
        dev_st_u2_pol(reinterpret_cast<uint2*>(dst_blk + base_r + 0 * 192) + half, make_uint2(hi0, hi1), el);
        dev_st_u2_pol(reinterpret_cast<uint2*>(dst_blk + base_r + 1 * 192) + half, make_uint2(mid0, mid1), el);
        dev_st_u2_pol(reinterpret_cast<uint2*>(dst_blk + base_r + 2 * 192) + half, make_uint2(lo0, lo1), el);
    }
}

// Exact float -> double through integer registers, keeping the 1/64-rate FP64 pipe for the
// arithmetic that needs it. Subnormals take the hardware conversion.
__device__ __forceinline__ double dev_f32_to_f64_bits(float f) {
    const uint32_t u = __float_as_uint(f), mag = u & 0x7fffffffu;
    if (__builtin_expect(mag - 0x00800000u >= 0x7f000000u, 0)) { // zero, subnormal, inf, nan
        if (mag == 0u) return __hiloint2double(static_cast<int>(u), 0);
        return static_cast<double>(f);
    }
    return __hiloint2double(
        static_cast<int>((u & 0x80000000u) | ((mag >> 3) + 0x38000000u)), static_cast<int>(u << 29));
}

// Exact 0-ULP Warp-16 Sinkhorn-20 matching `rt_mhc_split_sinkhorn_kernel` bit-for-bit.
__device__ __forceinline__ void dev_p21b_sinkhorn_hw16(
    int gm, int sl, const float* __restrict__ mx24,
    const void* __restrict__ hc_scale, uint32_t scale_dtype,
    const void* __restrict__ hc_base,  uint32_t base_dtype,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    uint32_t hmask
) {
    const float sc0 = dev_load_dense_elem(hc_scale, scale_dtype, 0);
    const float sc1 = dev_load_dense_elem(hc_scale, scale_dtype, 1);
    const float sc2 = dev_load_dense_elem(hc_scale, scale_dtype, 2);
    if (sl < 4) {
        const float b_pre  = dev_load_dense_elem(hc_base, base_dtype, sl);
        const float b_post = dev_load_dense_elem(hc_base, base_dtype, 4 + sl);
        const float z_pre  = fmaf(mx24[sl], sc0, b_pre);
        const float z_post = fmaf(mx24[4 + sl], sc1, b_post);
        out_pre[static_cast<size_t>(gm) * 4 + sl]  = (1.0f / (1.0f + expf(-z_pre))) + ds41::kHcEps;
        out_post[static_cast<size_t>(gm) * 4 + sl] = 2.0f / (1.0f + expf(-z_post));
    }
    const int base_lane = static_cast<int>(threadIdx.x & 16);
    const int r = sl >> 2;
    const int c = sl & 3;
    const int r_base = base_lane + (r << 2);
    const float b_comb = dev_load_dense_elem(hc_base, base_dtype, 8 + sl);
    float v = fmaf(mx24[8 + sl], sc2, b_comb);
    {
        const float r0 = __shfl_sync(hmask, v, r_base + 0);
        const float r1 = __shfl_sync(hmask, v, r_base + 1);
        const float r2 = __shfl_sync(hmask, v, r_base + 2);
        const float r3 = __shfl_sync(hmask, v, r_base + 3);
        const float ev = expf(v - fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)));
        const float e0 = __shfl_sync(hmask, ev, r_base + 0);
        const float e1 = __shfl_sync(hmask, ev, r_base + 1);
        const float e2 = __shfl_sync(hmask, ev, r_base + 2);
        const float e3 = __shfl_sync(hmask, ev, r_base + 3);
        v = ev / (e0 + e1 + e2 + e3) + ds41::kHcEps;
    }
    {
        const float c0 = __shfl_sync(hmask, v, base_lane + 0 + c);
        const float c1 = __shfl_sync(hmask, v, base_lane + 4 + c);
        const float c2 = __shfl_sync(hmask, v, base_lane + 8 + c);
        const float c3 = __shfl_sync(hmask, v, base_lane + 12 + c);
        v /= (c0 + c1 + c2 + c3 + ds41::kHcEps);
    }
    #pragma unroll 4
    for (int it = 0; it < ds41::kHcSinkhornIters - 1; ++it) {
        const float r0 = __shfl_sync(hmask, v, r_base + 0);
        const float r1 = __shfl_sync(hmask, v, r_base + 1);
        const float r2 = __shfl_sync(hmask, v, r_base + 2);
        const float r3 = __shfl_sync(hmask, v, r_base + 3);
        v /= (r0 + r1 + r2 + r3 + ds41::kHcEps);
        const float c0 = __shfl_sync(hmask, v, base_lane + 0 + c);
        const float c1 = __shfl_sync(hmask, v, base_lane + 4 + c);
        const float c2 = __shfl_sync(hmask, v, base_lane + 8 + c);
        const float c3 = __shfl_sync(hmask, v, base_lane + 12 + c);
        v /= (c0 + c1 + c2 + c3 + ds41::kHcEps);
    }
    out_comb[static_cast<size_t>(gm) * 16 + sl] = v;
}

// Pass 24C: Discard dead 128B L2 cache line on ephemeral `x_scratch` after Pass 2 read
// so L2 does not waste LPDDR5X write bandwidth flushing dead scratch rows back to DRAM.
__device__ __forceinline__ void dev_p21b_discard_l2_128b(void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(ptr) : "memory");
#else
    (void)ptr;
#endif
}

// ============================================================================
// Pass 21B Unified 128T (TRUE 2 CTAs/SM) Super-Fused Prefill mHC Kernel
//   MODE == 0 : Attn Post-Update + FFN Pre-Mix + Fused Sinkhorn (`mhc_router`, optional h4_out)
//   MODE == 1 : FFN Post-Update (`skip_h4b` recompute) + Next Attn Pre-Mix + Fused Sinkhorn (`mhc_pre`)
//   MODE == 2 : Standalone Attn Pre-Mix + Fused Sinkhorn (L0, L1, L14 — ZERO FP64 pipe stalls!)
//
// Features:
//   - Always reads pre-split 3xBF16 `hc_fn_hilo` via `cp.async` (L2-hot from once/layer presplit).
//   - Uses separate L2-pinned `x_scratch` (dead `d_q_local_`) EVEN when `write_x_norm == 1`!
//   - Writes final `out_x_norm` with `el` when `x_norm_evict_last == true` (L2-hot for Router BF16!).
//   - Coalesced `uint4` FP8 + coalesced `uint4` scale flush via dead `smA_u4` (16x fewer scale stores!).
//   - Fused Warp-16 Sinkhorn-20 in dead `smA_u4` (0-ULP bit-exact, zero separate kernel launch!).
//   - 100% 0-ULP bit-exact and 100% BINV=1!
// ============================================================================
// PIPE (DS41_PREFILL_MHC_PIPE): same arithmetic in the same order. Row loads for block d+1 are
// issued before block d is processed, and FP32 -> FP64 conversions use integer registers.
// SUB_F32 (one rank): bit 0 = `attn_sub` is FP32, bit 1 = `ffn_sub` is, and it is rounded to BF16 here, as
// rt_mhc_post_update_next_fused_p13e_kernel does. In MODE 1 `attn_*` is the first update of h4 and `ffn_*` the second,
// whatever sublayers they come from.
template <int MODE, bool DEFER_FFN_NORM = false, bool PIPE = false, int SUB_F32 = 0>
__global__ __launch_bounds__(128, 2) void rt_mhc_p21b_128t_kernel(
    __nv_bfloat16* h4_inout,                         // [M, 4, H] (read-only in MODE 0/2; in-place RW in MODE 1)
    const void* __restrict__ attn_sub,               // [M, H] BF16 or FP32 (MODE 0/1)
    // Without __restrict__: callers pass one buffer as attn_hc_post and out_post_next, or attn_hc_comb and out_comb_next.
    // A block reads the coefficients of its 16 rows before it writes them.
    const float* attn_hc_post,                       // [M, 4] (MODE 0/1)
    const float* attn_hc_comb,                       // [M, 16] (MODE 0/1)
    const void* __restrict__ ffn_sub,                // [M, H] or, BF16 only, [nb, stride, band_cols] (MODE 1)
    const float* ffn_hc_post,                        // [M, 4] (MODE 1)
    const float* ffn_hc_comb,                        // [M, 16] (MODE 1)
    const float* __restrict__ pre_mix_next,          // [M, 4]
    const uint4* __restrict__ hc_fn_hilo,            // Pre-split [H/64, 4, 3, 24, 64]
    const void* __restrict__ hc_scale, uint32_t scale_dtype,
    const void* __restrict__ hc_base,  uint32_t base_dtype,
    const __nv_bfloat16* __restrict__ norm_w_next,   // [H] BF16
    __nv_bfloat16* __restrict__ h4_out_opt,          // optional [M, 4, H] (MODE 0 when !use_skip_h4b)
    float* __restrict__ out_pre_next,                // [M, 4]
    float* out_post_next,                            // [M, 4]
    float* out_comb_next,                            // [M, 16]
    __nv_bfloat16* __restrict__ x_scratch,           // optional separate L2-pinned [grid*16, H] scratch
    __nv_bfloat16* __restrict__ out_x_norm,          // [M, H]
    uint8_t* __restrict__ out_act_fp8,               // optional [M, H]
    uint8_t* __restrict__ out_act_scale,             // optional [M, H/32]
    uint8_t* __restrict__ out_moe_ag_packed,         // optional [M, ag_row_bytes]
    int M, int H, float eps, int write_x_norm, bool x_norm_evict_last,
    int ffn_band_cols = 0, int ffn_band_row_stride = 0,
    int ag_row_bytes = ds41::prefill_p21b::kMoeAgRowBytes,
    float* __restrict__ ffn_inv_rms = nullptr
) {
    static_assert(!DEFER_FFN_NORM || MODE == 0 || (MODE == 1 && SUB_F32 != 0));
    constexpr int M_TILE = 16;
    constexpr int K_STEP = 64;

    const int tid = static_cast<int>(threadIdx.x);
    const int role = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wn = role * 8;
    const int row_u = tid >> 3;
    const int c8    = tid & 7;
    const int row_swz_u = c8 ^ (row_u & 7);

    const int a_row = lane & 15, a_swz = a_row & 7, a_c1 = lane >> 4;
    const int b_row = wn + (lane & 7), b_swz = b_row & 7, b_c3 = (lane >> 3) & 3;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) uint4 smA_u4[4][M_TILE][8];
    __shared__ __align__(16) uint4 smB_u4[4][3][24][8];
    __shared__ float sm_attn_comb[MODE == 1 ? M_TILE : 1][16];
    __shared__ float sm_attn_post[MODE == 1 ? M_TILE : 1][4];
    __shared__ float sm_comb[MODE != 2 ? M_TILE : 1][16];
    __shared__ float sm_post[MODE != 2 ? M_TILE : 1][4];
    __shared__ float sm_pm[M_TILE][4];
    __shared__ float sm_rsqrt[M_TILE];
    __shared__ float sm_x_rsqrt[M_TILE];

    const int H4 = 4 * H;
    const int n_blks = H >> 6;
    const int k_blocks = H >> 5;
    const int sc_sub = c8 & 3;
    const int sc_half = c8 >> 2;
    uint4* smB_flat = &smB_u4[0][0][0][0];

    const int total_m_tiles = (M + M_TILE - 1) / M_TILE;
    const size_t scratch_x_base_u = static_cast<size_t>(static_cast<int>(blockIdx.x) * M_TILE + row_u) * H;
    // P43B hands the rounded pre-mix to a separate grid. Persistent CTAs must
    // retain every row, even when the ordinary scratch fits only one wave.
    __nv_bfloat16* x_tmp_ptr = (!DEFER_FFN_NORM && x_scratch) ? x_scratch : out_x_norm;
    const bool use_scratch = !DEFER_FFN_NORM && ((x_scratch != nullptr) ||
                             ((write_x_norm == 0) && (static_cast<int>(gridDim.x) * M_TILE <= M)));

    auto pair_unsafe = [](uint32_t w) -> uint32_t {
        const uint32_t a0 = w & 0x7FFFu;
        const uint32_t a1 = (w >> 16) & 0x7FFFu;
        return ((a0 != 0u) & ((a0 - 0x2080u) >= 0x3F00u)) |
               ((a1 != 0u) & ((a1 - 0x2080u) >= 0x3F00u));
    };

    for (int mt = static_cast<int>(blockIdx.x); mt < total_m_tiles; mt += static_cast<int>(gridDim.x)) {
        const int m_cta = mt * M_TILE;
        const int gm_u  = m_cta + row_u;

        if constexpr (MODE == 1) {
            for (int u = tid; u < M_TILE * 16; u += 128) {
                const int r = u >> 4, c = u & 15, gm = m_cta + r;
                sm_attn_comb[r][c] = (gm < M) ? __ldg(attn_hc_comb + static_cast<size_t>(gm) * 16 + c) : 0.0f;
                sm_comb[r][c]      = (gm < M) ? __ldg(ffn_hc_comb  + static_cast<size_t>(gm) * 16 + c) : 0.0f;
            }
            if (tid < M_TILE * 4) {
                const int r = tid >> 2, c = tid & 3, gm = m_cta + r;
                sm_attn_post[r][c] = (gm < M) ? __ldg(attn_hc_post + static_cast<size_t>(gm) * 4 + c) : 0.0f;
                sm_post[r][c]      = (gm < M) ? __ldg(ffn_hc_post  + static_cast<size_t>(gm) * 4 + c) : 0.0f;
                sm_pm[r][c]        = (gm < M) ? __ldg(pre_mix_next + static_cast<size_t>(gm) * 4 + c) : 0.0f;
            }
        } else if constexpr (MODE == 0) {
            for (int u = tid; u < M_TILE * 16; u += 128) {
                const int r = u >> 4, c = u & 15, gm = m_cta + r;
                sm_comb[r][c] = (gm < M) ? __ldg(attn_hc_comb + static_cast<size_t>(gm) * 16 + c) : 0.0f;
            }
            if (tid < M_TILE * 4) {
                const int r = tid >> 2, c = tid & 3, gm = m_cta + r;
                sm_post[r][c] = (gm < M) ? __ldg(attn_hc_post + static_cast<size_t>(gm) * 4 + c) : 0.0f;
                sm_pm[r][c]   = (gm < M) ? __ldg(pre_mix_next + static_cast<size_t>(gm) * 4 + c) : 0.0f;
            }
        } else {
            if (tid < M_TILE * 4) {
                const int r = tid >> 2, c = tid & 3, gm = m_cta + r;
                sm_pm[r][c] = (gm < M) ? __ldg(pre_mix_next + static_cast<size_t>(gm) * 4 + c) : 0.0f;
            }
        }
        __syncthreads();

        const float pm0 = sm_pm[row_u][0], pm1 = sm_pm[row_u][1];
        const float pm2 = sm_pm[row_u][2], pm3 = sm_pm[row_u][3];
        const size_t h4_base_u = static_cast<size_t>(gm_u) * 4 * H;
        const size_t x_base_u  = static_cast<size_t>(gm_u) * H;
        const size_t x_tmp_base_u = use_scratch ? scratch_x_base_u : x_base_u;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float dm0 = 0.0f, dm1 = 0.0f, dm2 = 0.0f, dm3 = 0.0f;
        float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float gp0 = 0.0f, gp1 = 0.0f, gp2 = 0.0f, gp3 = 0.0f;
        float g01_0 = 0.0f, g01_1 = 0.0f, g01_2 = 0.0f, g01_3 = 0.0f;
        double sq_h4_acc = 0.0;
        double sq_x_acc  = 0.0;

        constexpr bool ATTN_F32 = (SUB_F32 & 1) != 0, FFN_F32 = (SUB_F32 & 2) != 0;
        struct RowIn { uint4 h[4]; std::conditional_t<ATTN_F32, float4[2], uint4[1]> attn; std::conditional_t<FFN_F32, float4[2], uint4[1]> ffn; };
        // BF16 values of eight columns of a sublayer output.
        auto sub_pairs = [](const auto& in, float2 (&out)[4]) {
            if constexpr (sizeof(in) == 2 * sizeof(float4)) {
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    out[2 * k]     = __bfloat1622float2(__floats2bfloat162_rn(in[k].x, in[k].y));
                    out[2 * k + 1] = __bfloat1622float2(__floats2bfloat162_rn(in[k].z, in[k].w));
                }
            } else {
                const uint32_t w[4] = {in[0].x, in[0].y, in[0].z, in[0].w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) out[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[k]));
            }
        };
        auto load_sub = [&](auto& in, const void* sub, size_t off) {
            if constexpr (sizeof(in) == 2 * sizeof(float4)) {
                #pragma unroll
                for (int k = 0; k < 2; ++k)
                    in[k] = dev_ld_f4_cg_pol(reinterpret_cast<const float4*>(static_cast<const float*>(sub) + off + 4 * k), ef);
            } else {
                in[0] = dev_ld_u4_pol(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(sub) + off), ef);
            }
        };
        auto load_row = [&](int blk) {
            const int col = (blk << 6) + c8 * 8;
            RowIn in;
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                in.h[r] = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_inout + h4_base_u + r * H + col), ef);
            if constexpr (MODE != 2) load_sub(in.attn, attn_sub, x_base_u + col);
            if constexpr (MODE == 1) {
                size_t sub_off;
                if (ffn_band_cols > 0) {
                    const int b = (ffn_band_cols == (H >> 1))
                        ? ((col >= ffn_band_cols) ? 1 : 0)
                        : (col / ffn_band_cols);
                    const int lb = col - b * ffn_band_cols;
                    const int fm = (ffn_band_row_stride > 0) ? ffn_band_row_stride : M;
                    sub_off = (static_cast<size_t>(b) * static_cast<size_t>(fm) + static_cast<size_t>(gm_u))
                            * static_cast<size_t>(ffn_band_cols) + static_cast<size_t>(lb);
                } else {
                    sub_off = x_base_u + col;
                }
                load_sub(in.ffn, ffn_sub, sub_off);
            }
            return in;
        };
        auto to_f64 = [](float f) { return PIPE ? dev_f32_to_f64_bits(f) : static_cast<double>(f); };
        RowIn ahead;
        if constexpr (PIPE) {
            if (gm_u < M) ahead = load_row(0);
        }

        for (int d_blk = 0; d_blk < n_blks; ++d_blk) {
            const uint4* w_blk = hc_fn_hilo + static_cast<size_t>(d_blk) * 2304u;
            #pragma unroll
            for (int u = 0; u < 18; ++u) {
                dev_cp_async_16b_pol(smB_flat + u * 128 + tid, w_blk + u * 128 + tid, el);
            }
            dev_cp_async_commit();

            const int col = (d_blk << 6) + c8 * 8;
            if (gm_u < M) {
                const RowIn in = PIPE ? ahead : load_row(d_blk);
                if constexpr (PIPE) {
                    if (d_blk + 1 < n_blks) ahead = load_row(d_blk + 1);
                }
                const uint4 v0 = in.h[0], v1 = in.h[1], v2 = in.h[2], v3 = in.h[3];

                if constexpr (MODE == 2) {
                    const uint4 vv[4] = {v0, v1, v2, v3};
                    float2 xacc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
                    float sq_h4_hi = 0.0f, sq_h4_lo = 0.0f;
                    double sq_h4_ext = 0.0;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        smA_u4[r][row_u][row_swz_u] = vv[r];
                        const float pmr = (r == 0) ? pm0 : ((r == 1) ? pm1 : ((r == 2) ? pm2 : pm3));
                        const uint32_t aw[4] = {vv[r].x, vv[r].y, vv[r].z, vv[r].w};
                        float2 bfv[4];
                        uint32_t any_bad = 0u;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            bfv[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aw[k]));
                            any_bad |= pair_unsafe(aw[k]);
                            xacc[k].x = fmaf(pmr, bfv[k].x, xacc[k].x);
                            xacc[k].y = fmaf(pmr, bfv[k].y, xacc[k].y);
                        }
                        if (__builtin_expect(any_bad == 0u, 1)) {
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                dev_twosum_f32(sq_h4_hi, sq_h4_lo, bfv[k].x * bfv[k].x);
                                dev_twosum_f32(sq_h4_hi, sq_h4_lo, bfv[k].y * bfv[k].y);
                            }
                        } else {
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                sq_h4_ext += static_cast<double>(bfv[k].x) * static_cast<double>(bfv[k].x)
                                           + static_cast<double>(bfv[k].y) * static_cast<double>(bfv[k].y);
                            }
                        }
                    }
                    if (PIPE && sq_h4_ext == 0.0) sq_h4_acc += to_f64(sq_h4_hi) + to_f64(sq_h4_lo); // x + 0.0 == x
                    else sq_h4_acc += (to_f64(sq_h4_hi) + to_f64(sq_h4_lo)) + sq_h4_ext;
                    uint32_t xw[4];
                    float2 xbf[4];
                    uint32_t x_bad = 0u;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(xacc[k].x, xacc[k].y);
                        xw[k] = *reinterpret_cast<const uint32_t*>(&b2);
                        xbf[k] = __bfloat1622float2(b2);
                        x_bad |= pair_unsafe(xw[k]);
                    }
                    if (__builtin_expect(x_bad == 0u, 1)) {
                        float shi = 0.0f, slo = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            dev_twosum_f32(shi, slo, xbf[k].x * xbf[k].x);
                            dev_twosum_f32(shi, slo, xbf[k].y * xbf[k].y);
                        }
                        sq_x_acc += to_f64(shi) + to_f64(slo);
                    } else {
                        double sx = 0.0;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            sx += static_cast<double>(xbf[k].x) * static_cast<double>(xbf[k].x)
                                + static_cast<double>(xbf[k].y) * static_cast<double>(xbf[k].y);
                        }
                        sq_x_acc += sx;
                    }
                    dev_st_u4_pol(reinterpret_cast<uint4*>(x_tmp_ptr + x_tmp_base_u + col),
                                  make_uint4(xw[0], xw[1], xw[2], xw[3]), el);
                } else {
                    const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
                    const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
                    const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
                    const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};
                    float2 s0[4], s1[4], s2[4], s3[4], sub[4];
                    if constexpr (MODE == 1) {
                        float2 ha0[4], ha1[4], ha2[4], ha3[4], asub[4];
                        sub_pairs(in.attn, asub);
                        sub_pairs(in.ffn, sub);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            ha0[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
                            ha1[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
                            ha2[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
                            ha3[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));
                        }
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const float ac0 = sm_attn_comb[row_u][0 * 4 + r];
                            const float ac1 = sm_attn_comb[row_u][1 * 4 + r];
                            const float ac2 = sm_attn_comb[row_u][2 * 4 + r];
                            const float ac3 = sm_attn_comb[row_u][3 * 4 + r];
                            const float apr = sm_attn_post[row_u][r];
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                const float2 bfv = __bfloat1622float2(dev_mhc_mix_pair(
                                    ac0, ac1, ac2, ac3, apr, ha0[k], ha1[k], ha2[k], ha3[k], asub[k]));
                                if (r == 0)      s0[k] = bfv;
                                else if (r == 1) s1[k] = bfv;
                                else if (r == 2) s2[k] = bfv;
                                else             s3[k] = bfv;
                            }
                        }
                    } else {
                        sub_pairs(in.attn, sub);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            s0[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
                            s1[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
                            s2[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
                            s3[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));
                        }
                    }

                    float2 xacc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
                    float sq_h4_hi = 0.0f, sq_h4_lo = 0.0f;
                    double sq_h4_ext = 0.0;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float c0 = sm_comb[row_u][0 * 4 + r], c1 = sm_comb[row_u][1 * 4 + r];
                        const float c2 = sm_comb[row_u][2 * 4 + r], c3 = sm_comb[row_u][3 * 4 + r];
                        const float pr = sm_post[row_u][r];
                        const float pmr = (r == 0) ? pm0 : ((r == 1) ? pm1 : ((r == 2) ? pm2 : pm3));
                        uint32_t ow[4];
                        float2 bfv[4];
                        uint32_t any_bad = 0u;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const __nv_bfloat162 b2 = dev_mhc_mix_pair(
                                c0, c1, c2, c3, pr, s0[k], s1[k], s2[k], s3[k], sub[k]);
                            ow[k] = *reinterpret_cast<const uint32_t*>(&b2);
                            bfv[k] = __bfloat1622float2(b2);
                            any_bad |= pair_unsafe(ow[k]);
                            xacc[k].x = fmaf(pmr, bfv[k].x, xacc[k].x);
                            xacc[k].y = fmaf(pmr, bfv[k].y, xacc[k].y);
                        }
                        if (__builtin_expect(any_bad == 0u, 1)) {
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                dev_twosum_f32(sq_h4_hi, sq_h4_lo, bfv[k].x * bfv[k].x);
                                dev_twosum_f32(sq_h4_hi, sq_h4_lo, bfv[k].y * bfv[k].y);
                            }
                        } else {
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                sq_h4_ext += static_cast<double>(bfv[k].x) * static_cast<double>(bfv[k].x)
                                           + static_cast<double>(bfv[k].y) * static_cast<double>(bfv[k].y);
                            }
                        }
                        const uint4 out_u4 = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                        if constexpr (MODE == 1) {
                            dev_st_u4_pol(reinterpret_cast<uint4*>(h4_inout + h4_base_u + r * H + col), out_u4, ef);
                        } else if (h4_out_opt != nullptr) {
                            dev_st_u4_pol(reinterpret_cast<uint4*>(h4_out_opt + h4_base_u + r * H + col), out_u4, ef);
                        }
                        smA_u4[r][row_u][row_swz_u] = out_u4;
                    }
                    if (PIPE && sq_h4_ext == 0.0) sq_h4_acc += to_f64(sq_h4_hi) + to_f64(sq_h4_lo); // x + 0.0 == x
                    else sq_h4_acc += (to_f64(sq_h4_hi) + to_f64(sq_h4_lo)) + sq_h4_ext;

                    uint32_t xw[4];
                    float2 xbf[4];
                    uint32_t x_bad = 0u;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(xacc[k].x, xacc[k].y);
                        xw[k] = *reinterpret_cast<const uint32_t*>(&b2);
                        xbf[k] = __bfloat1622float2(b2);
                        x_bad |= pair_unsafe(xw[k]);
                    }
                    if (__builtin_expect(x_bad == 0u, 1)) {
                        float shi = 0.0f, slo = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            dev_twosum_f32(shi, slo, xbf[k].x * xbf[k].x);
                            dev_twosum_f32(shi, slo, xbf[k].y * xbf[k].y);
                        }
                        sq_x_acc += to_f64(shi) + to_f64(slo);
                    } else {
                        double sx = 0.0;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            sx += static_cast<double>(xbf[k].x) * static_cast<double>(xbf[k].x)
                                + static_cast<double>(xbf[k].y) * static_cast<double>(xbf[k].y);
                        }
                        sq_x_acc += sx;
                    }
                    dev_st_u4_pol(reinterpret_cast<uint4*>(x_tmp_ptr + x_tmp_base_u + col),
                                  make_uint4(xw[0], xw[1], xw[2], xw[3]), el);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r) smA_u4[r][row_u][row_swz_u] = make_uint4(0u, 0u, 0u, 0u);
            }
            dev_cp_async_wait0();
            __syncthreads();

            if (role < 3) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    #pragma unroll
                    for (int ks2 = 0; ks2 < 2; ++ks2) {
                        const int c4 = ks2 * 4;
                        uint32_t a0, a1, a2, a3, na0, na1, na2, na3, b0, b1, b2, b3;
                        dev_ldmatrix_x4(a0, a1, a2, a3, &smA_u4[r][a_row][(c4 + a_c1) ^ a_swz]);
                        dev_ldmatrix_x4(na0, na1, na2, na3, &smA_u4[r][a_row][(c4 + 2 + a_c1) ^ a_swz]);
                        dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][0][b_row][(c4 + b_c3) ^ b_swz]);
                        dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                        dev_mma_m16n8k16_bf16(d0, d1, d2, d3, na0, na1, na2, na3, b2, b3);
                        dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][1][b_row][(c4 + b_c3) ^ b_swz]);
                        dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, a0, a1, a2, a3, b0, b1);
                        dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, na0, na1, na2, na3, b2, b3);
                        dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][2][b_row][(c4 + b_c3) ^ b_swz]);
                        dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, b0, b1);
                        dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, na0, na1, na2, na3, b2, b3);
                    }
                }
                if (n_blks == 80 && (d_blk & 1) == 1) {
                    const float v0 = d0 + (dm0 + dl0), v1 = d1 + (dm1 + dl1);
                    const float v2 = d2 + (dm2 + dl2), v3 = d3 + (dm3 + dl3);
                    d0 = d1 = d2 = d3 = dm0 = dm1 = dm2 = dm3 = dl0 = dl1 = dl2 = dl3 = 0.0f;
                    const int sk = (d_blk >> 1) & 3;
                    if (sk == 0)      { gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3; }
                    else if (sk == 1) { g01_0 = gp0 + v0; g01_1 = gp1 + v1; g01_2 = gp2 + v2; g01_3 = gp3 + v3; }
                    else if (sk == 2) { gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3; }
                    else { acc0 += g01_0 + (gp0 + v0); acc1 += g01_1 + (gp1 + v1); acc2 += g01_2 + (gp2 + v2); acc3 += g01_3 + (gp3 + v3); }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sq_h4_acc += __shfl_xor_sync(0xFFFFFFFFu, sq_h4_acc, off);
            sq_x_acc  += __shfl_xor_sync(0xFFFFFFFFu, sq_x_acc,  off);
        }
        if (c8 == 0) {
            sm_rsqrt[row_u]   = static_cast<float>(1.0 / sqrt(sq_h4_acc / static_cast<double>(H4) + static_cast<double>(eps)));
            sm_x_rsqrt[row_u] = static_cast<float>(1.0 / sqrt(sq_x_acc  / static_cast<double>(H)  + static_cast<double>(eps)));
        }
        __syncthreads();

        // Reuse dead smA_u4 (8,192 B) as sm_mix[16][24] (1,536 B) -> Fused Warp-16 Sinkhorn-20!
        float* sm_mix = reinterpret_cast<float*>(&smA_u4[0][0][0]);
        if (role < 3) {
            const float t0 = (n_blks == 80) ? acc0 : ((d0 + dm0) + dl0);
            const float t1 = (n_blks == 80) ? acc1 : ((d1 + dm1) + dl1);
            const float t2 = (n_blks == 80) ? acc2 : ((d2 + dm2) + dl2);
            const float t3 = (n_blks == 80) ? acc3 : ((d3 + dm3) + dl3);
            const int r0 = g, r1 = g + 8, c0 = wn + t * 2;
            const float rs0 = sm_rsqrt[r0], rs1 = sm_rsqrt[r1];
            sm_mix[r0 * 24 + c0] = t0 * rs0; sm_mix[r0 * 24 + c0 + 1] = t1 * rs0;
            sm_mix[r1 * 24 + c0] = t2 * rs1; sm_mix[r1 * 24 + c0 + 1] = t3 * rs1;
        }
        __syncthreads();
        {
            const int hw_id = tid >> 4;
            const int sl    = tid & 15;
            const uint32_t hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int rl = p * 8 + hw_id;
                const int gm = m_cta + rl;
                if (gm < M) {
                    dev_p21b_sinkhorn_hw16(gm, sl, sm_mix + rl * 24, hc_scale, scale_dtype, hc_base, base_dtype,
                                           out_pre_next, out_post_next, out_comb_next, hmask);
                }
            }
        }
        __syncthreads();

        if constexpr (DEFER_FFN_NORM) {
            if (c8 == 0 && gm_u < M) ffn_inv_rms[gm_u] = sm_x_rsqrt[row_u];
            continue;
        }

        // Pass 2: RMSNorm + MXFP8 Quant with COALESCED uint4 FP8 + COALESCED uint4 scale flush!
        const float inv_rms = sm_x_rsqrt[row_u];
        const uint64_t x_out_pol = x_norm_evict_last ? el : ef;
        uint8_t* sm_fp8_buf = reinterpret_cast<uint8_t*>(&smA_u4[0][0][0]); // 1,024 B (16 x 64)
        uint8_t* sm_sc_buf  = sm_fp8_buf + 1024;                            // 2,560 B (16 x 160)
        const size_t ag_rb  = (ag_row_bytes > 0)
            ? static_cast<size_t>(ag_row_bytes)
            : static_cast<size_t>(ds41::prefill_p21b::kMoeAgRowBytes);

        for (int d_off = 0; d_off < H; d_off += K_STEP) {
            const int col = d_off + c8 * 8;
            float2 fy[4];
            uint32_t yw[4];
            float amax = 0.0f;
            if (gm_u < M) {
                const uint4 xv = dev_ld_u4_pol(reinterpret_cast<const uint4*>(x_tmp_ptr + x_tmp_base_u + col),
                                               use_scratch ? el : ef);
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w_next + col));
                const uint32_t xa[4] = {xv.x, xv.y, xv.z, xv.w};
                const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[k]));
                    const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[k]));
                    const __nv_bfloat162 b = __floats2bfloat162_rn(fw.x * (fx.x * inv_rms), fw.y * (fx.y * inv_rms));
                    yw[k] = *reinterpret_cast<const uint32_t*>(&b);
                    fy[k] = __bfloat1622float2(b);
                    amax = fmaxf(amax, fmaxf(fabsf(fy[k].x), fabsf(fy[k].y)));
                }
                if (write_x_norm) {
                    dev_st_u4_pol(reinterpret_cast<uint4*>(out_x_norm + x_base_u + col),
                                  make_uint4(yw[0], yw[1], yw[2], yw[3]), x_out_pol);
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            if (gm_u < M) {
                const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
                const float is  = dev_ue8m0_to_inv_float(s);
                const uint32_t p0 = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[0].x * is))))
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[0].y * is)))) << 8)
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[1].x * is)))) << 16)
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[1].y * is)))) << 24);
                const uint32_t p1 = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[2].x * is))))
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[2].y * is)))) << 8)
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[3].x * is)))) << 16)
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[3].y * is)))) << 24);
                *reinterpret_cast<uint2*>(sm_fp8_buf + row_u * 64 + c8 * 8) = make_uint2(p0, p1);
                if (sc_sub == 0) {
                    sm_sc_buf[row_u * k_blocks + (d_off >> 5) + sc_half] = s;
                }
            }
            __syncwarp();
            if (use_scratch && gm_u < M && c8 == 0) {
                void* xp = static_cast<void*>(x_tmp_ptr + x_tmp_base_u + d_off);
                if ((reinterpret_cast<uintptr_t>(xp) & 127u) == 0u) {
                    dev_p21b_discard_l2_128b(xp);
                }
            }
            if ((c8 & 1) == 0 && gm_u < M) {
                const int c16 = c8 >> 1;
                const uint4 f4 = reinterpret_cast<const uint4*>(sm_fp8_buf + row_u * 64)[c16];
                if (out_act_fp8 != nullptr) {
                    dev_st_u4_pol(reinterpret_cast<uint4*>(out_act_fp8 + x_base_u + d_off) + c16, f4, ef);
                }
                if (out_moe_ag_packed != nullptr) {
                    dev_st_u4_pol(reinterpret_cast<uint4*>(out_moe_ag_packed + static_cast<size_t>(gm_u) * ag_rb + d_off) + c16, f4, ef);
                }
            }
        }
        __syncthreads();
        if (out_act_scale != nullptr || out_moe_ag_packed != nullptr) {
            const int sc_u4_per_row = k_blocks >> 4; // 160 / 16 = 10
            const uint4* sm_sc4 = reinterpret_cast<const uint4*>(sm_sc_buf);
            for (int u = tid; u < M_TILE * sc_u4_per_row; u += 128) {
                const int r = u / sc_u4_per_row;
                const int c16 = u - r * sc_u4_per_row;
                const int gm = m_cta + r;
                if (gm < M) {
                    const uint4 sv = sm_sc4[u];
                    if (out_act_scale != nullptr) {
                        dev_st_u4_pol(reinterpret_cast<uint4*>(out_act_scale + static_cast<size_t>(gm) * k_blocks) + c16, sv, ef);
                    }
                    if (out_moe_ag_packed != nullptr) {
                        dev_st_u4_pol(reinterpret_cast<uint4*>(out_moe_ag_packed + static_cast<size_t>(gm) * ag_rb + H) + c16, sv, ef);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Every P21B launch goes through here, so one switch selects the variant for all paths.
template <int MODE, bool DEFER_FFN_NORM = false, int SUB_F32 = 0, class... Args>
inline void launch_mhc_p21b(int grid, cudaStream_t stream, Args... args) {
    if (ds41::prefill_p21b::env_prefill_mhc_pipe())
        rt_mhc_p21b_128t_kernel<MODE, DEFER_FFN_NORM, true, SUB_F32><<<grid, 128, 0, stream>>>(args...);
    else
        rt_mhc_p21b_128t_kernel<MODE, DEFER_FFN_NORM, false, SUB_F32><<<grid, 128, 0, stream>>>(args...);
}

#endif // defined(__CUDACC__) && defined(DS41_PREFILL_MHC_P21B_DEFINE_KERNELS)
