#pragma once
// ============================================================================
// ds41_prefill_w1w3_tiled.cuh — Blackwell sm_121a 96x192x128 TMA +
//   `setmaxnreg` Warp-Specialized Prefill MoE W1W3 Kernel
//
//   keeps one CTA per (expert, N tile) when
//   DS41_P24D_MTILE_REUSE=1. The default is one CTA per M tile.
//   DS41_W1W3_P24D_GRP=3 bounds persistence at three M tiles per CTA
//   and takes precedence over full-expert reuse. All schedules use the
//   same packed E4M3 conversion after exact-1214 SwiGLU.
//
//   Architecture (GB10 sm_121a, 48 SMs, 4 warp schedulers/SM, 99 KiB SMEM):
//     - Tile shape: `96x192x128` (2x less X_fp8 traffic & 1.5x less W1/W3
//       traffic vs `64x96x128`, reusing existing per-expert and
//       contiguous-stack `box=(64B, 96) SWIZZLE_64B` TMA descriptors!).
//     - Full-tile (`m_sub_act == 3`) branchless interleaved `A-held / B-streamed`
//       inner MMA loop (149 TF compute ceiling on GB10!).
//     - SMEM-staged coalesced `uint4` SwiGLU+MXFP8 epilogue (`evict_first`).
//     - Expert-Local N-Major work order (`P24dWorkItem`, 8 bytes/item, reuses
//       existing `d_p16a_work_items_` without touching `d_moe_tile_ei_` for W2).
//     - Full production feature parity:
//         * Raw UE8M0 & Hybrid Mode-1/2/3 weight scales (Warp-Direct Compact
//           `ScaleRowCompact` in WS, hoisted `ScaleRowCompact` in 384T)
//         * Per-expert `d_w1_tmaps`/`d_w3_tmaps` AND `__grid_constant__` stacked
//           `w1_stack_tmap`/`w3_stack_tmap`
//         * Zero-Unpack direct `moe_ag_buf` (`x_fp8_b`, `ag_split_m`,
//           `ag_row_stride`) resolved once into `sm_xptr[96]`/`sm_xscptr[96]`
//         * Hardware TMA OOB-safe for any `I_rank % 32 == 0` (both `576` & `512`!)
//     - Original benchmark results before persistent M tiling:
//         1) `rt_prefill_moe_w1w3_p24d_ws_kernel` (512T = 4 Producer warps @
//            `setmaxnreg.dec(32)` + 12 Consumer warps `2x6` @ `setmaxnreg.inc(160)`,
//            sizeof(SmemW1W3P24dWs) dynamic SMEM): fastest at large `M >= 12000`
//            (+10.7%..+16.1% vs Pass 18C, up to 134.1 TF!).
//         2) `rt_prefill_moe_w1w3_p24d_384t_kernel` (384T = 12 warps `2x6`,
//            sizeof(SmemW1W3P24d384t) dynamic SMEM): fastest at medium `M = 4096..11999`
//            (+5.8%..+12.3% vs Pass 18C).
// ============================================================================

#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_prefill_w2_reuse_policy.hpp"
#include "ds41_prefill_compact_queues.hpp"
#include "ds41_prefill_moe_tma.cuh"
#include "ds41_prefill_paired_32k.hpp"
#include "ds41_prefill_tma.cuh"
#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp2_prefill_tma.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef __CUDACC__
#include "ds41_prefill_expert_scan.cuh"
#endif

namespace ds41::prefill_w1w3_p24d {

// ============================================================================
// 1. Host-Compilable Policy, Env Gates, & Work Item Layout (tested in test-host)
// ============================================================================
inline constexpr int kW1W3P24dMTile       = 96;
inline constexpr int kW1W3P24dNTile       = 192;
inline constexpr int kW1W3P24dKStep       = 128;
inline constexpr int kW1W3P24dMinMAuto    = 4096;
inline constexpr int kW1W3P24dMinMForce   = 129;
inline constexpr int kW1W3P24dWsMinMAuto  = 12000;
inline constexpr int kP43aMinM            = 3584; // Matches the minimum ping-pong chunk size.
inline constexpr int kP43aMaxM            = 32768; // Supports paired 32K W1/W3 (<= 2432 hot tiles << 65535)

struct P24dWorkItem {
    // M offsets are multiples of 96. Low two bits count additional tiles
    // owned by this CTA. -1 retains the original full-expert schedule.
    int32_t  m_off;
    uint16_t ei;
    uint16_t nt;
};
static_assert(sizeof(P24dWorkItem) == 8, "P24dWorkItem must remain 8 bytes to reuse d_p16a_work_items_");

inline bool parse_w1w3_p43a(const char* v) noexcept {
    if (!v || !*v) return true;
    return std::strcmp(v, "1") == 0;
}

inline bool env_w1w3_p43a() noexcept {
    static const bool on = parse_w1w3_p43a(std::getenv("DS41_PP_W1W3_P43A"));
    return on;
}

// `min_m`: the expert waves of one and two nodes take smaller chunks and have their own row minimum.
inline constexpr bool use_p43a(int m, int h, int i, bool reuse, int group, int cutoff, int min_m = kP43aMinM) noexcept {
    // Each expert's row count bounds its last tile, so M need not be a power
    // of two. The TMA and P24D gates set the automatic minimum of 4096.
    return m >= min_m && m <= kP43aMaxM && h == 5120 && ds41::prefill_moe::has_tile_kernel_inst(i) &&
           !reuse && group == 1 && cutoff < 0;
}
// Alias retained for callers checking width-parameterized P43A eligibility (now handled by use_p43a).
inline constexpr bool use_p43a_for_width(int m, int h, int i, bool reuse, int group, int cutoff) noexcept {
    return use_p43a(m, h, i, reuse, group, cutoff);
}

inline int env_w1w3_p24d_grp() noexcept {
    const char* v = std::getenv("DS41_W1W3_P24D_GRP");
    return v && std::strcmp(v, "3") == 0 ? 3 : 1;
}

inline bool env_p24d_mtile_reuse() noexcept {
    if (env_w1w3_p24d_grp() == 3) return false;
    const char* raw = std::getenv("DS41_P24D_MTILE_REUSE");
    return raw && (raw[0] == '1' || raw[0] == 't' || raw[0] == 'T' || raw[0] == 'y' || raw[0] == 'Y');
}

#ifdef __CUDACC__
#define DS41_P24D_HD __host__ __device__ __forceinline__
#else
#define DS41_P24D_HD inline
#endif

// The same traversal drives both WS roles, 384T and the host coverage test.
// Encode the actual number of extra tiles, not just the group size. The
// expert count may include a final M32/M64 tile owned by a different queue.
static_assert(kW1W3P24dMTile % 4 == 0);
struct P24dMTiles {
    int m_off;
    int rows;
    int first;
    int last;

    DS41_P24D_HD P24dMTiles(P24dWorkItem it, int count) noexcept
        : m_off(it.m_off < 0 ? 0 : it.m_off & ~3), rows(count), first(m_off),
          last(it.m_off < 0 ? count - 1 : first + (it.m_off & 3) * kW1W3P24dMTile) {}

    DS41_P24D_HD bool has_next() const noexcept {
        return m_off < last && rows - m_off > kW1W3P24dMTile;
    }
    DS41_P24D_HD bool evict_last() const noexcept {
        return first == last ? rows > kW1W3P24dMTile : has_next();
    }
    DS41_P24D_HD void advance() noexcept {
        m_off = has_next() ? m_off + kW1W3P24dMTile : rows;
    }
};

// Each expert writes a disjoint interval of the original N-major table.
DS41_P24D_HD int work_count_96(int rows, int n_tiles, bool reuse, int group = 1) noexcept {
    if (rows <= 0) return 0;
    const int stride = kW1W3P24dMTile * group;
    return n_tiles * (reuse ? 1 : 1 + (rows - 1) / stride);
}

DS41_P24D_HD void emit_work_96(int ei, int rows, int n_tiles, bool reuse, int pos,
                               int limit, P24dWorkItem* out, int group = 1) noexcept {
    for (int n = 0; n < n_tiles && pos < limit; ++n) {
        for (int m = 0; m < rows && pos < limit; m += kW1W3P24dMTile * group) {
            const int remaining = (rows - 1 - m) / kW1W3P24dMTile;
            const int extra = remaining < group ? remaining : group - 1;
            out[pos++] = {reuse ? -1 : (m | extra), static_cast<uint16_t>(ei), static_cast<uint16_t>(n)};
            if (reuse) break;
        }
    }
}

DS41_P24D_HD int build_work_96(const int32_t* expert_offs, int n_act, int n_tiles,
                               int max_work, bool reuse, P24dWorkItem* out_items, int group = 1) noexcept {
    int w = 0;
    for (int ei = 0; ei < n_act && w < max_work; ++ei) {
        const int cnt = expert_offs[ei + 1] - expert_offs[ei];
        emit_work_96(ei, cnt, n_tiles, reuse, w, max_work, out_items, group);
        w += work_count_96(cnt, n_tiles, reuse, group);
    }
    return w < max_work ? w : max_work;
}

// P43A: mix weight-streaming, single-tile experts with multi-tile experts
// in the same 48-CTA wave. Each wave holds 16 M tiles x three N panels at
// width 576 and 12 x four at 768. The panel count comes from InterWidth, so
// a queue must be built by the instance of the width that will read it.
// One prefix suffices: <= 1408 M tiles in either half, including padding.
DS41_P24D_HD int p43a_count(int rows) noexcept {
    return rows > 96 ? (rows + 95) / 96 : (int(rows > 0) << 16);
}

template <int InterWidth = 576>
DS41_P24D_HD int p43a_blocks(int total) noexcept {
    return (InterWidth / kW1W3P24dNTile) * ((total & 65535) + (total >> 16));
}

template <int InterWidth = 576>
DS41_P24D_HD void emit_p43a(int ei, int rows, int begin, int total, int limit,
                            P24dWorkItem* out) noexcept {
    constexpr int NT = InterWidth / kW1W3P24dNTile;  // N panels per M tile (3@576, 4@768, 6@1152)
    constexpr int PER = 48 / NT;                     // M tiles per wave (16@576, 12@768, 8@1152)
    static_assert(ds41::prefill_moe::has_tile_kernel_inst(InterWidth) && InterWidth % kW1W3P24dNTile == 0 && PER * NT == 48);
    if (rows <= 0) return;
    const int hot = total & 65535, cold = total >> 16;
    const int share = (PER * hot + (hot + cold) / 2) / (hot + cold);
    const int hot_run = (share == 0 && hot) ? 1 : (share == PER && cold) ? PER - 1 : share;
    const bool multi = rows > 96;
    const int run = multi ? hot_run : PER - hot_run;
    const int other = multi ? cold : hot;
    int idx = multi ? (begin & 65535) : (begin >> 16);
    const int tiles = (rows + 95) / 96;
    int wave = idx / run;
    for (int first = 0; first < tiles;) {
        // Hot run first, then cold. Clamp the opposite prefix once that
        // class runs out so the last waves have no holes or dummy CTAs.
        const int before = (wave + int(!multi)) * (PER - run);
        int pos = NT * (idx + (before < other ? before : other));
        const int room = (wave + 1) * run - idx;
        const int end = first + room < tiles ? first + room : tiles;
        // Keep equal weight panels adjacent for short runs, and swap to M-tile
        // outer / N-panel inner when a single expert fills >= 6 tiles in a wave
        // so all NT panels of one M-tile reuse the activation block in L2.
        if (end - first >= 6) {
            for (int j = first; j < end && pos < limit; ++j)
                for (int n = 0; n < NT && pos < limit; ++n)
                    out[pos++] = {96 * j, uint16_t(ei), uint16_t(n)};
        } else {
            for (int n = 0; n < NT; ++n)
                for (int j = first; j < end && pos < limit; ++j)
                    out[pos++] = {96 * j, uint16_t(ei), uint16_t(n)};
        }
        idx += end - first;
        first = end;
        ++wave;
    }
}

#undef DS41_P24D_HD

inline int parse_env_tristate(const char* v) noexcept {
    if (!v || v[0] == '\0') return -1;
    return (std::atoi(v) != 0) ? 1 : 0;
}

inline int env_w1w3_p24d_mode() noexcept {
    static const int s_mode = parse_env_tristate(std::getenv("DS41_W1W3_P24D"));
    return s_mode;
}

inline int env_w1w3_p24d_ws_mode() noexcept {
    static const int s_mode = parse_env_tristate(std::getenv("DS41_W1W3_P24D_WS"));
    return s_mode;
}

inline constexpr int compute_n_tiles_192(int I_rank) noexcept {
    return (I_rank + kW1W3P24dNTile - 1) / kW1W3P24dNTile;
}

inline constexpr int compute_max_work_items(int M, int I_rank, int num_experts = ds41::kNumRoutedExperts, int group = 1) noexcept {
    const int n_tiles = compute_n_tiles_192(I_rank);
    const int stride = group * kW1W3P24dMTile;
    const int max_m_tiles = (M * ds41::kTopK + stride - 1) / stride + num_experts;
    return max_m_tiles * n_tiles;
}

// With whole small experts removed, the tightest case is two tiles for
// 97 rows. The P41H bound of at least 65 rows per tile no longer applies.
inline constexpr int p43a_sized_blocks(int m, int n_tiles, int limit) noexcept {
    const int blocks = (2 * m * ds41::kTopK / 97) * n_tiles;
    return blocks < limit ? blocks : limit;
}

inline bool use_sized_queues(int M, int I, int capacity, bool reuse, bool requested) {
    return requested && !reuse && M > 128 && capacity >=
        p37b::queue_capacity(compute_max_work_items(M, I), compute_n_tiles_192(I));
}

inline constexpr bool should_use_ws_variant(int M, int ws_env_mode) noexcept {
    if (ws_env_mode == 0) return false;
    if (ws_env_mode > 0)  return true;
    return M >= kW1W3P24dWsMinMAuto;
}

inline bool can_use_w1w3_p24d(
    int M,
    int H,
    int I_rank,
    bool has_tmaps,
    bool zipf_interleave,
    int env_mode,
    uintptr_t x_fp8_addr,
    uintptr_t x_scale_addr,
    bool has_work_buf,
    int work_cap
) noexcept {
    if (env_mode == 0) return false;
    if (!has_tmaps || zipf_interleave || !has_work_buf) return false;
    if (H < 128 || (H & 127) != 0) return false;
    if (I_rank < 32 || (I_rank & 31) != 0) return false;
    if ((x_fp8_addr & 15u) != 0u || (x_scale_addr & 15u) != 0u) return false;
    if (work_cap < compute_max_work_items(M, I_rank)) return false;
    const int min_m = (env_mode > 0) ? kW1W3P24dMinMForce : kW1W3P24dMinMAuto;
    return M >= min_m;
}

#ifdef __CUDACC__
#define DS41_W1W3_P24D_HD __host__ __device__ __forceinline__
#else
#define DS41_W1W3_P24D_HD inline
#endif

// Mode-1 hybrid scale row payload length in bytes: 1 bit per 32-element K block.
DS41_W1W3_P24D_HD constexpr int mode1_payload_bytes(int k_blks) noexcept {
    return (k_blks + 7) >> 3;
}

DS41_W1W3_P24D_HD constexpr uint32_t replicate_u8x4(uint8_t base) noexcept {
    return static_cast<uint32_t>(base) * 0x01010101u;
}

// Expand 4 packed 1-bit deltas into 4 UE8M0 scale bytes added to replicated base.
// Valid Mode-1 rows guarantee base + delta <= 255 (zero inter-byte carry).
DS41_W1W3_P24D_HD constexpr uint32_t unpack_mode1_4(uint32_t base_rep, uint32_t bits4) noexcept {
    const uint32_t delta4 = ((bits4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return base_rep + delta4;
}

// Expand 4 packed 2-bit deltas (1 byte) into 4 UE8M0 scale bytes added to replicated base.
// Valid Mode-2 rows guarantee base + delta <= 255 (zero inter-byte carry).
DS41_W1W3_P24D_HD constexpr uint32_t unpack_mode2_4(uint32_t base_rep, uint32_t bv8) noexcept {
    const uint32_t bv = bv8 & 0xFFu;
    const uint32_t d02 = (bv * 0x1001u) & 0x00030003u;
    const uint32_t d13 = (bv * 0x00040040u) & 0x03000300u;
    return base_rep + d02 + d13;
}

// Bounds-safe Mode-1 bitmask preload (up to 160 K-blocks = 20 payload bytes = 5 u32 words).
// Fast path at shipped H=5120 (k_blks=160, nbytes=20) loads 5 full u32 words;
// smaller admitted H (e.g., H=4096 -> 16 bytes, H=128 -> 1 byte) never reads past nbytes.
template <typename LoadU8>
DS41_W1W3_P24D_HD void preload_mode1_words(
    const uint8_t* payload, int k_blks, uint32_t (&hw)[5], LoadU8 ld_u8
) noexcept {
    const int nbytes = mode1_payload_bytes(k_blks);
    if (nbytes == 20) {
#if defined(__CUDA_ARCH__)
        #pragma unroll
#endif
        for (int j = 0; j < 5; ++j) {
            const int off = j * 4;
            hw[j] = static_cast<uint32_t>(ld_u8(payload + off))
                  | (static_cast<uint32_t>(ld_u8(payload + off + 1)) << 8)
                  | (static_cast<uint32_t>(ld_u8(payload + off + 2)) << 16)
                  | (static_cast<uint32_t>(ld_u8(payload + off + 3)) << 24);
        }
        return;
    }
#if defined(__CUDA_ARCH__)
    #pragma unroll
#endif
    for (int j = 0; j < 5; ++j) {
        const int off = j * 4;
        uint32_t w = 0u;
        if (off + 3 < nbytes) {
            w = static_cast<uint32_t>(ld_u8(payload + off))
              | (static_cast<uint32_t>(ld_u8(payload + off + 1)) << 8)
              | (static_cast<uint32_t>(ld_u8(payload + off + 2)) << 16)
              | (static_cast<uint32_t>(ld_u8(payload + off + 3)) << 24);
        } else {
#if defined(__CUDA_ARCH__)
            #pragma unroll
#endif
            for (int b = 0; b < 4; ++b) {
                if (off + b < nbytes) {
                    w |= static_cast<uint32_t>(ld_u8(payload + off + b)) << (b * 8);
                }
            }
        }
        hw[j] = w;
    }
}

#undef DS41_W1W3_P24D_HD

// ============================================================================
// 2. CUDA Device Kernels & Host Launch Wrapper (sm_121a)
// ============================================================================
#ifdef __CUDACC__

namespace detail {

__device__ __forceinline__ uint64_t p24d_evict_first_pol() { return ds41::prim::evict_first_pol(); }
__device__ __forceinline__ uint64_t p24d_evict_last_pol() { return ds41::prim::evict_last_pol(); }
__device__ __forceinline__ void p24d_st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) { ds41::prim::st_u4_pol(ptr, v, pol); }

__device__ __forceinline__ void p24d_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}

// Tensor maps are read by a proxy of their own, which a kernel start does not synchronize with earlier writes to
// device memory (PTX ISA, "API synchronization"). The thread that issues the copies must acquire a rewritten map.
__device__ __forceinline__ void p24d_acquire_tmap(const CUtensorMap* map) {
    asm volatile("fence.proxy.tensormap::generic.acquire.sys [%0], 128;" :: "l"(map) : "memory");
}

__device__ __forceinline__ void p24d_mbar_arrive(uint64_t* mbar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t maddr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                 :: "r"(maddr) : "memory");
#else
    (void)mbar;
#endif
}

template <int NREGS>
__device__ __forceinline__ void p24d_setmaxnreg_inc() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(NREGS));
#endif
}

template <int NREGS>
__device__ __forceinline__ void p24d_setmaxnreg_dec() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(NREGS));
#endif
}

__device__ __forceinline__ uint8_t p24d_ue8m0_from_amax_fp8(float amax) { return ds41::prim::ue8m0_from_amax_fp8(amax); }
__device__ __forceinline__ float p24d_ue8m0_to_inv_float(uint8_t s) { return ds41::prim::ue8m0_to_inv_float(s); }

// cvt.rn.satfinite.e4m3x2.f32 packs PTX operands (hi, lo). The CUDA
// intrinsic takes (lo, hi) and handles that reversal. No fmin/fmax here:
// a clamp would turn NaNs into finite values before the SATFINITE conversion.
__device__ __forceinline__ uint16_t p24d_pack_e4m3x2(float lo, float hi) {
    return __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void p24d_load_expand_b(
    const uint4* smB, int col, int kb_in, int t, uint32_t& b0, uint32_t& b1
) {
    const int swb = kb_in ^ ((col >> 1) & 3);
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&smB[col * 4 + swb]);
    const uint32_t pk = __byte_perm(
        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p + t * 2)),
        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p + 8 + t * 2)),
        0x5410u);
    ds41::prefill_moe_tma::p18c_expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
}

// Compact scale row decoder (supports Raw UE8M0 & Hybrid Mode-1/2/3)
struct ScaleRowCompact {
    const uint8_t* sp_row = nullptr;
    uint32_t meta = 0u;     // bits 0..7=mode (0=raw,1=m1,2=m2,3=m3,255=oob), 16=aligned16, 17=preload_m1
    uint32_t base_rep = 0u; // hoisted replicated Mode-1/2 base byte (base * 0x01010101u)
    uint32_t hw0 = 0u, hw1 = 0u, hw2 = 0u, hw3 = 0u, hw4 = 0u;

    __device__ __forceinline__ static uint32_t ld_u32_ua(const uint8_t* p) {
        return static_cast<uint32_t>(__ldg(p))
             | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
             | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
             | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
    }

    __device__ __forceinline__ void init(
        const uint8_t* s_e, const uint32_t* o_e, int sc_row, int k_blks, int I_dim
    ) {
        if (sc_row >= I_dim) {
            meta = 255u;
            base_rep = 0u;
            return;
        }
        const uint32_t pm1 = (k_blks <= 160) ? (1u << 17) : 0u;
        if (o_e == nullptr) {
            sp_row = s_e + static_cast<size_t>(sc_row) * static_cast<size_t>(k_blks);
            base_rep = 0u;
            meta = (((reinterpret_cast<uintptr_t>(sp_row) & 15u) == 0u) && ((k_blks & 15) == 0))
                ? (1u << 16) : 0u;
        } else {
            sp_row = s_e + __ldg(o_e + sc_row);
            const uint32_t md = __ldg(sp_row);
            base_rep = 0u;
            if (md == 1u) {
                base_rep = replicate_u8x4(__ldg(sp_row + 1));
                if (pm1) {
                    uint32_t hw[5];
                    preload_mode1_words(sp_row + 2, k_blks, hw, [](const uint8_t* p) { return __ldg(p); });
                    hw0 = hw[0]; hw1 = hw[1]; hw2 = hw[2]; hw3 = hw[3]; hw4 = hw[4];
                }
            } else if (md == 2u) {
                base_rep = replicate_u8x4(__ldg(sp_row + 1));
            }
            // Hybrid raw rows include a mode byte before the scales.
            // Headerless raw tensors use the separate o_e == nullptr path.
            if (md == 0u) ++sp_row;
            meta = md | pm1;
        }
    }

    // Row of the S1 or S3 table of an offloaded expert, raw or packed.
    __device__ __forceinline__ void init_slot(const uint8_t* table, bool is_s1, int sc_row, int k_blks, int I_dim) {
        if (sc_row >= I_dim) {
            meta = 255u;
            return;
        }
        const auto r = ds41::tp2::open_slot_scale_row(table, static_cast<uint32_t>(sc_row), static_cast<uint32_t>(k_blks),
                                                      ds41::tp2::s13_to_wide_rows(I_dim, is_s1));
        sp_row   = r.row;
        base_rep = replicate_u8x4(static_cast<uint8_t>(r.base));
        const bool raw = r.mode == ds41::tp2::kScaleRowRaw;
        const bool aligned16 = raw && (reinterpret_cast<uintptr_t>(sp_row) & 15u) == 0u && (k_blks & 15) == 0;
        meta = (raw ? 0u : r.mode) | (aligned16 ? (1u << 16) : 0u);
    }

    __device__ __forceinline__ uint32_t load(int ks) {
        const uint32_t md = meta & 0xFFu;
        if (md == 255u) return 0x7F7F7F7Fu;
        if (md == 1u) {
            const uint32_t bits = (meta & (1u << 17))
                ? ((ds41::prefill_moe_tma::p18c_sel5(ks >> 3, hw0, hw1, hw2, hw3, hw4) >> ((ks & 7) * 4)) & 0xFu)
                : ((static_cast<uint32_t>(__ldg(sp_row + 2 + (ks >> 1))) >> ((ks & 1) * 4)) & 0xFu);
            return unpack_mode1_4(base_rep, bits);
        }
        if (md == 2u) {
            const uint32_t bv = __ldg(sp_row + 2 + ks);
            return unpack_mode2_4(base_rep, bv);
        }
        const int kb0 = ks * 4;
        if (md == 0u) {
            if (meta & (1u << 16)) {
                const int sub = ks & 3;
                if (sub == 0) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(sp_row + kb0));
                    hw0 = v.x; hw1 = v.y; hw2 = v.z; hw3 = v.w;
                }
                return ds41::prefill_moe_tma::p18c_sel4(sub, hw0, hw1, hw2, hw3);
            }
            return ld_u32_ua(sp_row + kb0);
        }
        return ld_u32_ua(sp_row + 1 + kb0);
    }
};

// Lean scale decoder for WS consumers (Mode-1 hw0..hw4 live in SMEM; base_rep hoisted!)
struct ScaleRowSmemM1 {
    const uint8_t* sp_row = nullptr;
    uint32_t meta = 0u;     // bits 0..7=mode, 17=preload_m1
    uint32_t base_rep = 0u; // hoisted replicated Mode-1/2 base byte (base * 0x01010101u)

    __device__ __forceinline__ static uint32_t ld_u32_ua(const uint8_t* p) {
        return static_cast<uint32_t>(__ldg(p))
             | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
             | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
             | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
    }

    __device__ __forceinline__ void init(
        const uint8_t* s_e, const uint32_t* o_e, int sc_row, int k_blks, int I_dim
    ) {
        if (sc_row >= I_dim) {
            meta = 255u;
            base_rep = 0u;
            return;
        }
        const uint32_t pm1 = (k_blks <= 160) ? (1u << 17) : 0u;
        if (o_e == nullptr) {
            sp_row = s_e + static_cast<size_t>(sc_row) * static_cast<size_t>(k_blks);
            meta = 0u;
            base_rep = 0u;
        } else {
            sp_row = s_e + __ldg(o_e + sc_row);
            const uint32_t md = __ldg(sp_row);
            base_rep = (md == 1u || md == 2u) ? replicate_u8x4(__ldg(sp_row + 1)) : 0u;
            // Hybrid raw rows include a mode byte before the scales.
            // Headerless raw tensors use the separate o_e == nullptr path.
            if (md == 0u) ++sp_row;
            meta = md | pm1;
        }
    }

    // Row of the S1 or S3 table of an offloaded expert, raw or packed.
    __device__ __forceinline__ void init_slot(const uint8_t* table, bool is_s1, int sc_row, int k_blks, int I_dim) {
        if (sc_row >= I_dim) {
            meta = 255u;
            return;
        }
        const auto r = ds41::tp2::open_slot_scale_row(table, static_cast<uint32_t>(sc_row), static_cast<uint32_t>(k_blks),
                                                      ds41::tp2::s13_to_wide_rows(I_dim, is_s1));
        sp_row   = r.row;
        base_rep = replicate_u8x4(static_cast<uint8_t>(r.base));
        meta     = r.mode == ds41::tp2::kScaleRowRaw ? 0u : r.mode;
    }

    __device__ __forceinline__ uint32_t load(int ks, const uint32_t* sm_hw5) const {
        const uint32_t md = meta & 0xFFu;
        if (md == 255u) return 0x7F7F7F7Fu;
        if (md == 1u) {
            const uint32_t bits = (meta & (1u << 17))
                ? ((sm_hw5[ks >> 3] >> ((ks & 7) * 4)) & 0xFu)
                : ((static_cast<uint32_t>(__ldg(sp_row + 2 + (ks >> 1))) >> ((ks & 1) * 4)) & 0xFu);
            return unpack_mode1_4(base_rep, bits);
        }
        if (md == 2u) {
            const uint32_t bv = __ldg(sp_row + 2 + ks);
            return unpack_mode2_4(base_rep, bv);
        }
        const int kb0 = ks * 4;
        if (md == 0u) {
            return ld_u32_ua(sp_row + kb0);
        }
        return ld_u32_ua(sp_row + 1 + kb0);
    }
};

} // namespace detail

// ============================================================================
// 2A. Expert-Local N-Major Work-Item Builder for M_TILE=96, N_TILE=192
// ============================================================================
// The joint CSR scan already has the compact expert ID and A+B row
// count. Reuse its CTA to emit exactly the standalone N-major table.
// InterWidth only shapes the P43A queue; the other queues take n_tiles.
template <int InterWidth = 576>
struct CsrWork96T {
    P24dWorkItem* items;
    int32_t* num_work;
    int n_tiles;
    int capacity;
    bool reuse;
    bool sized = false;
    int sparse_cutoff = -1;
    int group = 1;
    bool p43a = false;

    __device__ __forceinline__ void operator()(int ei, int rows) const {
        if (!items) return;
        // Each tail queue grows from its own count at the end of the
        // allocation. Prefix all 384 threads, including empty experts.
        if (sized) {
            __shared__ int tail_sums[2][12];
            // Pulling a multi-tile expert's tail into a separate launch
            // would stream its weights twice. Only size whole small experts.
            const int shape = p43a && rows > 96 ? 96 : p37b::tail_tile(rows, sparse_cutoff);
            const int off = rows > 0 ? ((rows - 1) / 96) * 96 : 0;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const bool owns = shape == 32 * (j + 1);
                const auto q = ds41_expert_prefix(owns ? n_tiles : 0, tail_sums[j]);
                auto* base = items + capacity - (j + 1) * (ds41::kNumRoutedExperts * n_tiles + 1);
                if (threadIdx.x == 0) base->m_off = q.total;
                if (owns) {
                    for (int n = 0; n < n_tiles; ++n)
                        base[1 + q.begin + n] = {off, uint16_t(ei), uint16_t(n)};
                }
            }
            if (shape != 96) rows = off;
        }
        __shared__ int sums[12];
        if (p43a) {
            const auto q = ds41_expert_prefix(p43a_count(rows), sums);
            if (threadIdx.x == 0) *num_work = min(p43a_blocks<InterWidth>(q.total), capacity);
            emit_p43a<InterWidth>(ei, rows, q.begin, q.total, capacity, items);
            return;
        }
        const auto work = ds41_expert_prefix(work_count_96(rows, n_tiles, reuse, group), sums);
        if (threadIdx.x == 0) *num_work = min(work.total, capacity);
        if (rows > 0) emit_work_96(ei, rows, n_tiles, reuse, work.begin, capacity, items, group);
    }
};

using CsrWork96 = CsrWork96T<>;

template <int InterWidth = 576>
static __global__ void rt_p24d_build_work_96_kernel(
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ d_num_active,
    int n_tiles,
    int max_work,
    bool reuse,
    P24dWorkItem* __restrict__ out_items,
    int32_t* __restrict__ out_num_work,
    bool sized = false, int sparse_cutoff = -1,
    int32_t* sparse_ei = nullptr, int32_t* num_sparse = nullptr, uint32_t* sparse_ctr = nullptr,
    int group = 1, bool p43a = false
) {
    const int ei = threadIdx.x;
    const int rows = ei < *d_num_active ? expert_offs[ei + 1] - expert_offs[ei] : 0;
    if (sparse_ei) {
        // CED builds the P13C list in the same scan as all three P24D queues.
        __shared__ int sums[12];
        const bool mapped = rows > 0 && rows <= p37b::p13_rows(sparse_cutoff);
        const auto sparse = ds41_expert_prefix(int(mapped), sums);
        if (mapped) sparse_ei[sparse.begin] = ei;
        if (ei == 0) {
            *num_sparse = sparse.total;
            *sparse_ctr = 0;
        }
    }
    CsrWork96T<InterWidth>{out_items, out_num_work, n_tiles, max_work, reuse, sized, sparse_cutoff, group, p43a}(ei, rows);
}

// ============================================================================
// 2B. Shared Memory Layouts (fits 99 KiB GB10 sm_121a)
// ============================================================================
struct alignas(128) SmemW1W3P24dWs {
    union {
        struct {
            uint4 smA[2][96 * 8];    // 24 KiB
            uint4 smB1[2][192 * 4];  // 24 KiB
            uint4 smB3[2][192 * 4];  // 24 KiB -> 72 KiB
        } p;
        uint8_t smOut[96 * 192];     // 18 KiB (reuses p in epilogue!)
    } u;
    uint64_t       full_tma[2];
    uint64_t       full_cp[2];
    uint64_t       empty_mbar[2];
    uint32_t       smSFA[2][96];
    const uint8_t* sm_xptr[96];      // Pre-resolved X row ptr (supports zero-unpack!)
    const uint8_t* sm_xscptr[96];    // Pre-resolved X scale row ptr
    float          sm_rw[96];
    uint32_t       sm_m1_hw1[192][5]; // 3.75 KiB: preloaded Mode-1 W1 scale bitmasks (saves 5 regs/thread!)
    uint32_t       sm_m1_hw3[192][5]; // 3.75 KiB: preloaded Mode-1 W3 scale bitmasks (saves 5 regs/thread!)
    uint32_t       sm_ws1_ptr_lo[192]; // 0.75 KiB: pre-resolved W1 scale ptr low 32b (bank-conflict-free)
    uint32_t       sm_ws1_ptr_hi[192]; // 0.75 KiB: pre-resolved W1 scale ptr high 32b
    uint32_t       sm_ws3_ptr_lo[192]; // 0.75 KiB: pre-resolved W3 scale ptr low 32b
    uint32_t       sm_ws3_ptr_hi[192]; // 0.75 KiB: pre-resolved W3 scale ptr high 32b
    uint32_t       sm_ws1_meta[192];   // 0.75 KiB: W1 scale mode | pm1
    uint32_t       sm_ws3_meta[192];   // 0.75 KiB: W3 scale mode | pm1
    uint32_t       sm_ws1_base[192];   // 0.75 KiB: W1 replicated Mode-1/2 base byte
    uint32_t       sm_ws3_base[192];   // 0.75 KiB: W3 replicated Mode-1/2 base byte
    struct {
        P24dWorkItem it;
        int32_t e_start;
        int32_t e_cnt;
        int32_t n0;
        int32_t n_valid;
        int32_t e;
    } meta; // CTA-uniform metadata: prevents prologue scalars from spilling across setmaxnreg!
};
static_assert(sizeof(SmemW1W3P24dWs) <= 99 * 1024, "SmemW1W3P24dWs must fit 99 KiB sm_121a SMEM");

template<int Rows>
struct alignas(128) Smem384 {
    union {
        struct {
            uint4 smA[2][Rows * 8];
            uint4 smB1[2][192 * 4];  // 24 KiB
            uint4 smB3[2][192 * 4];
        } p;
        uint8_t smOut[Rows * 192];
    } u;
    uint64_t       mbar[2];
    uint32_t       smSFA[2][Rows];
    uint32_t       smSFB1[2][192];
    uint32_t       smSFB3[2][192];
    const uint8_t* sm_xptr[Rows];
    const uint8_t* sm_xscptr[Rows];
    float          sm_rw[Rows];
};
using SmemW1W3P24d384t = Smem384<96>;

// ============================================================================
// 2C. Kernel 1: `96x192x128` S2 TRUE `setmaxnreg` Warp-Specialized (512T)
//     Warps 0..11  (384T, 2x6): Consumers @ setmaxnreg.inc(160)
//     Warps 12..15 (128T):      Producers @ setmaxnreg.dec(32)
//
// EXPERT_WAVE (both kernels): one wave of the expert offload (W <= 2). The tensor maps were rewritten in place, the
// scale tables are those of expert slots (raw or packed rows), and the activations are plain [M, H] rows. Consumers
// get 152 registers and producers 56: with 32 the producers spill on nvcc 13.0.88. Both splits use all 64K registers
// of an SM. With FOUR_WAY as well, the rows are those of several chunks (tp2_prefill_tma::JoinedRows).
// ============================================================================
template <bool JOINED>
using RowSource = std::conditional_t<JOINED, ds41::tp2_prefill_tma::JoinedRows, ds41::paired_32k::AgSplit4>;

template <bool USE_GRID_CONST, bool PRIME_TMA = false, bool FOUR_WAY = false, bool EXPERT_WAVE = false>
__global__ __launch_bounds__(512, 1)
void rt_prefill_moe_w1w3_p24d_ws_kernel(
    const __grid_constant__ CUtensorMap tmW1_all,
    const __grid_constant__ CUtensorMap tmW3_all,
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float*   __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_experts,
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
    const P24dWorkItem* __restrict__ work_items,
    const int32_t* __restrict__ d_num_work,
    const uint8_t* __restrict__ x_fp8_b,
    int ag_split_m,
    int ag_row_stride,
    RowSource<FOUR_WAY && EXPERT_WAVE> ag4 = {}
) {
    constexpr int M_TILE = 96, N_TILE = 192, K_STEP = 128;
    constexpr uint32_t kTxBytes = 2u * static_cast<uint32_t>(N_TILE * (K_STEP / 2));

    const int wid = static_cast<int>(blockIdx.x);
    if (wid >= __ldg(d_num_work)) return;
    const P24dWorkItem it = work_items[wid];
    const int ei = static_cast<int>(it.ei);
    const int nt = static_cast<int>(it.nt);
    const int n0 = nt * N_TILE;
    if (n0 >= I_dim) return;
    const int n_valid = min(N_TILE, I_dim - n0);

    const int e_start = __ldg(expert_offs + ei);
    const int e_cnt   = __ldg(expert_offs + ei + 1) - e_start;
    if (P24dMTiles(it, e_cnt).first >= e_cnt) return;
    const int e       = __ldg(active_experts + ei);
    const int tid     = static_cast<int>(threadIdx.x);
    const int k_blks  = H >> 5;

    if constexpr (!USE_GRID_CONST) {
        // Thread 384 issues every tensor copy of this kernel.
        if (tid == (EXPERT_WAVE ? 384 : 0)) {
            if constexpr (EXPERT_WAVE) {
                detail::p24d_acquire_tmap(d_w1_tmaps + e);
                detail::p24d_acquire_tmap(d_w3_tmaps + e);
            }
            ds41::prefill_moe_tma::p18c_prefetch_tmap(d_w1_tmaps + e);
            ds41::prefill_moe_tma::p18c_prefetch_tmap(d_w3_tmaps + e);
        }
    }

    extern __shared__ __align__(128) uint8_t sm_raw[];
    auto& sm = *reinterpret_cast<SmemW1W3P24dWs*>(sm_raw);
    if (tid == 0) {
        sm.meta.it      = it;
        sm.meta.e_start = e_start;
        sm.meta.e_cnt   = e_cnt;
        sm.meta.n0      = n0;
        sm.meta.n_valid = n_valid;
        sm.meta.e       = e;
        ds41::prefill_tma::tma_mbar_init(&sm.full_tma[0], 1u);
        ds41::prefill_tma::tma_mbar_init(&sm.full_tma[1], 1u);
        ds41::prefill_tma::tma_mbar_init(&sm.full_cp[0], 128u);
        ds41::prefill_tma::tma_mbar_init(&sm.full_cp[1], 128u);
        ds41::prefill_tma::tma_mbar_init(&sm.empty_mbar[0], 384u);
        ds41::prefill_tma::tma_mbar_init(&sm.empty_mbar[1], 384u);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    if (tid < 384) {
        const bool is_s1 = (tid < N_TILE);
        const int col_loc = is_s1 ? tid : (tid - N_TILE);
        const int sc_row  = n0 + col_loc;
        const uint8_t*  s_e = is_s1 ? w1_s_ptrs[e] : w3_s_ptrs[e];
        detail::ScaleRowSmemM1 ws;
        if constexpr (EXPERT_WAVE) {
            ws.init_slot(s_e, is_s1, sc_row, k_blks, I_dim);
        } else {
            const uint32_t* o_e = is_s1 ? (w1_o_ptrs ? w1_o_ptrs[e] : nullptr) : (w3_o_ptrs ? w3_o_ptrs[e] : nullptr);
            ws.init(s_e, o_e, sc_row, k_blks, I_dim);
        }
        const uint64_t ws_addr = reinterpret_cast<uintptr_t>(ws.sp_row);
        if (is_s1) {
            sm.sm_ws1_ptr_lo[col_loc] = static_cast<uint32_t>(ws_addr);
            sm.sm_ws1_ptr_hi[col_loc] = static_cast<uint32_t>(ws_addr >> 32);
            sm.sm_ws1_meta[col_loc]   = ws.meta;
            sm.sm_ws1_base[col_loc]   = ws.base_rep;
        } else {
            sm.sm_ws3_ptr_lo[col_loc] = static_cast<uint32_t>(ws_addr);
            sm.sm_ws3_ptr_hi[col_loc] = static_cast<uint32_t>(ws_addr >> 32);
            sm.sm_ws3_meta[col_loc]   = ws.meta;
            sm.sm_ws3_base[col_loc]   = ws.base_rep;
        }
        if (k_blks <= 160 && (ws.meta & 0xFFu) == 1u && ws.sp_row != nullptr) {
            auto& dst = is_s1 ? sm.sm_m1_hw1[col_loc] : sm.sm_m1_hw3[col_loc];
            preload_mode1_words(ws.sp_row + 2, k_blks, dst, [](const uint8_t* p) { return __ldg(p); });
        }
    }
    __syncthreads();

    // Keep the 32/160-register warp groups separate throughout the M loop.
    // Once all consumers stage smOut, both roles drain it. No warp may
    // recycle the aliased pipeline storage until the final reader is done.
    auto drain = [&](int m_off, int m_valid, bool more) {
        asm volatile("barrier.sync 0, 512;\n" ::: "memory");
        const uint64_t ef   = detail::p24d_evict_first_pol();
        const int d_n0      = sm.meta.n0;
        const int pair_base = sm.meta.e_start + m_off;
        const int u4_per_row = sm.meta.n_valid >> 4;
        const int tot_u4 = m_valid * u4_per_row;
        for (int u = tid; u < tot_u4; u += 512) {
            const int mr = u / u4_per_row, c16 = u - mr * u4_per_row;
            detail::p24d_st_u4_pol(
                reinterpret_cast<uint4*>(act_fp8 + static_cast<size_t>(pair_base + mr) * static_cast<size_t>(I_dim) + d_n0) + c16,
                reinterpret_cast<const uint4*>(sm.u.smOut + mr * N_TILE)[c16], ef);
        }
        if (more) {
            ds41::prefill_tma::tma_fence_proxy_async_shared();
            asm volatile("barrier.sync 0, 512;\n" ::: "memory");
        }
    };

    if (tid >= 384) {
        detail::p24d_setmaxnreg_dec<EXPERT_WAVE ? 56 : 32>();
        const P24dWorkItem p_it = sm.meta.it;
        const int p_e_start = sm.meta.e_start;
        const int p_e_cnt   = sm.meta.e_cnt;
        const int p_n0      = sm.meta.n0;
        const int p_e       = sm.meta.e;
        const int p_k_blks  = H >> 5;
        const int p_k_steps = H / K_STEP;
        const int pt = tid - 384;
        const int n_tiles = (I_dim + N_TILE - 1) / N_TILE;
        const uint64_t x_pol = (static_cast<int>(p_it.nt) < n_tiles - 1) ? detail::p24d_evict_last_pol() : detail::p24d_evict_first_pol();

        // Each stage keeps its parity across M tiles, including odd K-step counts.
        // On later tiles even the first two issues consume prior empty arrivals.
        uint32_t empty_ph = 0u;
        #pragma unroll 1
        for (P24dMTiles tile(p_it, p_e_cnt); tile.m_off < p_e_cnt; tile.advance()) {
            const int m_off = tile.m_off;
            const int m_valid = min(M_TILE, p_e_cnt - m_off);
            const int a_lim = m_valid * 8;
            const uint64_t w_pol = tile.evict_last()
                ? detail::p24d_evict_last_pol() : detail::p24d_evict_first_pol();
            auto issue_weights = [&](int st, int k0) {
                if (pt == 0) {
                    const CUtensorMap* tm1 = USE_GRID_CONST ? &tmW1_all : (d_w1_tmaps + p_e);
                    const CUtensorMap* tm3 = USE_GRID_CONST ? &tmW3_all : (d_w3_tmaps + p_e);
                    const int y_base = USE_GRID_CONST ? (p_e * I_dim + p_n0) : p_n0;
                    ds41::prefill_tma::tma_mbar_arrive_expect_tx(&sm.full_tma[st], kTxBytes);
                    ds41::prefill_tma::tma_load_2d_hint(&sm.u.p.smB1[st][0],      tm1, k0 >> 1, y_base,      &sm.full_tma[st], w_pol);
                    ds41::prefill_tma::tma_load_2d_hint(&sm.u.p.smB1[st][96 * 4], tm1, k0 >> 1, y_base + 96, &sm.full_tma[st], w_pol);
                    ds41::prefill_tma::tma_load_2d_hint(&sm.u.p.smB3[st][0],      tm3, k0 >> 1, y_base,      &sm.full_tma[st], w_pol);
                    ds41::prefill_tma::tma_load_2d_hint(&sm.u.p.smB3[st][96 * 4], tm3, k0 >> 1, y_base + 96, &sm.full_tma[st], w_pol);
                }
            };
            // Only the first tile owns both empty stages without a wait.
            // Start the two independent TMA panels before resolving the
            // shuffled activation row pointers. Full/empty phases and the
            // consumer's ascending K order are unchanged.
            const bool prime = PRIME_TMA && m_off == tile.first;
            if (prime) {
                issue_weights(0, 0);
                if (p_k_steps > 1) issue_weights(1, K_STEP);
            }
            if (pt < M_TILE) {
                const int32_t rid = (pt < m_valid) ? __ldg(expert_rows + p_e_start + m_off + pt) : -1;
                sm.sm_rw[pt] = (pt < m_valid) ? __ldg(pair_rw + p_e_start + m_off + pt) : 0.0f;
                if (rid >= 0) {
                    if constexpr (FOUR_WAY && EXPERT_WAVE) {
                        const int s = rid >> ds41::tp2_prefill_tma::kJoinShift, r = rid & (ds41::tp2_prefill_tma::kJoinRows - 1);
                        sm.sm_xptr[pt]   = ag4.act[s]   + static_cast<size_t>(r) * static_cast<size_t>(H);
                        sm.sm_xscptr[pt] = ag4.scale[s] + static_cast<size_t>(r) * static_cast<size_t>(p_k_blks);
                    } else if constexpr (FOUR_WAY) {
                        const uint8_t* xp = ag4.resolve(rid);
                        sm.sm_xptr[pt]   = xp;
                        sm.sm_xscptr[pt] = xp + H;
                    } else if (!EXPERT_WAVE && ag_row_stride > 0) {
                        const uint8_t* xp = ds41::prefill_moe_tma::split_ag_row(
                            x_fp8, x_fp8_b, rid, ag_split_m, ag_row_stride);
                        sm.sm_xptr[pt]   = xp;
                        sm.sm_xscptr[pt] = xp + H;
                    } else {
                        sm.sm_xptr[pt]   = x_fp8   + static_cast<size_t>(rid) * static_cast<size_t>(H);
                        sm.sm_xscptr[pt] = x_scale + static_cast<size_t>(rid) * static_cast<size_t>(p_k_blks);
                    }
                } else {
                    sm.sm_xptr[pt]   = nullptr;
                    sm.sm_xscptr[pt] = nullptr;
                }
            }
            asm volatile("barrier.sync 1, 128;\n" ::: "memory");
            #pragma unroll 1
            for (int ks = 0; ks < p_k_steps; ++ks) {
                const int st = ks & 1;
                if (ks >= 2 || m_off != tile.first) {
                    ds41::prefill_tma::tma_mbar_wait(&sm.empty_mbar[st], (empty_ph >> st) & 1u);
                    empty_ph ^= (1u << st);
                }
                const int k0 = ks * K_STEP;
                if (!prime || ks >= 2) issue_weights(st, k0);
                uint4* dstA = &sm.u.p.smA[st][0];
                #pragma unroll
                for (int it_a = 0; it_a < 6; ++it_a) {
                    const int u = pt + it_a * 128;
                    if (u < a_lim) {
                        const int r = u >> 3, c = u & 7;
                        const uint8_t* rp = sm.sm_xptr[r];
                        if (rp != nullptr) {
                            ds41::prefill_moe_tma::p18c_cp_async_16b_pol(&dstA[r * 8 + (c ^ (r & 7))], rp + k0 + c * 16, x_pol);
                        }
                    }
                }
                ds41::prefill_moe_tma::p18c_cp_async_commit();
                if (pt < M_TILE) {
                    const uint8_t* xsc = sm.sm_xscptr[pt];
                    sm.smSFA[st][pt] = (xsc != nullptr)
                        ? __ldg(reinterpret_cast<const uint32_t*>(xsc + ks * 4))
                        : 0x7F7F7F7Fu;
                }
                ds41::prefill_moe_tma::p18c_cp_async_wait0();
                detail::p24d_mbar_arrive(&sm.full_cp[st]);
            }
            asm volatile("barrier.sync 0, 512;\n" ::: "memory");
            drain(m_off, m_valid, tile.has_next());
        }
    } else {
        detail::p24d_setmaxnreg_inc<EXPERT_WAVE ? 152 : 160>();
        const P24dWorkItem c_it = sm.meta.it;
        const int c_e_cnt   = sm.meta.e_cnt;
        const int c_k_steps = H / K_STEP;
        const int warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
        const int wm = (warp_id / 6) * 48, wn = (warp_id % 6) * 32;
        const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
        const int my_col_loc = wn + t * 8 + g;
        uint32_t full_ph = 0u;
        #pragma unroll 1
        for (P24dMTiles tile(c_it, c_e_cnt); tile.m_off < c_e_cnt; tile.advance()) {
            const int m_off = tile.m_off;
            const int m_valid = min(M_TILE, c_e_cnt - m_off);
            const int m_sub_act = min(3, max(0, (m_valid - wm + 15) >> 4));
            const bool warp_active = (m_sub_act > 0) && (sm.meta.n0 + wn < I_dim);
            const bool warp_full   = (m_sub_act == 3);

            float g0[3][4], g1[3][4], g2[3][4], g3[3][4];
            float u0[3][4], u1[3][4], u2[3][4], u3[3][4];
            #pragma unroll
            for (int mi = 0; mi < 3; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    g0[mi][ni] = g1[mi][ni] = g2[mi][ni] = g3[mi][ni] = 0.0f;
                    u0[mi][ni] = u1[mi][ni] = u2[mi][ni] = u3[mi][ni] = 0.0f;
                }
            }

            #pragma unroll 1
            for (int ks = 0; ks < c_k_steps; ++ks) {
                const int st = ks & 1;
                const uint32_t ph_bit = (full_ph >> st) & 1u;
                ds41::prefill_tma::tma_mbar_wait(&sm.full_tma[st], ph_bit);
                ds41::prefill_tma::tma_mbar_wait(&sm.full_cp[st],  ph_bit);
                full_ph ^= (1u << st);

                if (warp_active) {
                    const uint4* smA_c  = &sm.u.p.smA[st][0];
                    const uint4* smB1_c = &sm.u.p.smB1[st][0];
                    const uint4* smB3_c = &sm.u.p.smB3[st][0];
                    const uint32_t sfa0 = sm.smSFA[st][(t & 1) ? (wm + 0  + g + 8) : (wm + 0  + g)];
                    const uint32_t sfa1 = sm.smSFA[st][(t & 1) ? (wm + 16 + g + 8) : (wm + 16 + g)];
                    const uint32_t sfa2 = sm.smSFA[st][(t & 1) ? (wm + 32 + g + 8) : (wm + 32 + g)];
                    const auto* ws1_p = reinterpret_cast<const uint8_t*>(
                        static_cast<uintptr_t>(sm.sm_ws1_ptr_lo[my_col_loc]) |
                        (static_cast<uintptr_t>(sm.sm_ws1_ptr_hi[my_col_loc]) << 32));
                    const auto* ws3_p = reinterpret_cast<const uint8_t*>(
                        static_cast<uintptr_t>(sm.sm_ws3_ptr_lo[my_col_loc]) |
                        (static_cast<uintptr_t>(sm.sm_ws3_ptr_hi[my_col_loc]) << 32));
                    const detail::ScaleRowSmemM1 ws1{ws1_p, sm.sm_ws1_meta[my_col_loc], sm.sm_ws1_base[my_col_loc]};
                    const detail::ScaleRowSmemM1 ws3{ws3_p, sm.sm_ws3_meta[my_col_loc], sm.sm_ws3_base[my_col_loc]};
                    const uint32_t s1_m = ws1.load(ks, sm.sm_m1_hw1[my_col_loc]);
                    const uint32_t s3_m = ws3.load(ks, sm.sm_m1_hw3[my_col_loc]);
                    uint32_t sfb1_pk[4], sfb3_pk[4];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        sfb1_pk[ni] = __shfl_sync(0xFFFFFFFFu, s1_m, g * 4 + ni);
                        sfb3_pk[ni] = __shfl_sync(0xFFFFFFFFu, s3_m, g * 4 + ni);
                    }

                    auto compute_kb = [&](auto kb_tag) {
                        constexpr int kb_in = decltype(kb_tag)::value;
                        const int ac = kb_in * 2 + a_lane_c;
                        if (warp_full) {
                            uint32_t a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23;
                            const int r0 = wm + 0  + a_lane_r; detail::p24d_ldmatrix_x4(a00, a01, a02, a03, &smA_c[r0 * 8 + (ac ^ (r0 & 7))]);
                            const int r1 = wm + 16 + a_lane_r; detail::p24d_ldmatrix_x4(a10, a11, a12, a13, &smA_c[r1 * 8 + (ac ^ (r1 & 7))]);
                            const int r2 = wm + 32 + a_lane_r; detail::p24d_ldmatrix_x4(a20, a21, a22, a23, &smA_c[r2 * 8 + (ac ^ (r2 & 7))]);
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                const int col = wn + ni * 8 + g;
                                uint32_t b0, b1;
                                detail::p24d_load_expand_b(smB1_c, col, kb_in, t, b0, b1);
                                ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(g0[0][ni], g1[0][ni], g2[0][ni], g3[0][ni], a00, a01, a02, a03, b0, b1, sfa0, sfb1_pk[ni]);
                                ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(g0[1][ni], g1[1][ni], g2[1][ni], g3[1][ni], a10, a11, a12, a13, b0, b1, sfa1, sfb1_pk[ni]);
                                ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(g0[2][ni], g1[2][ni], g2[2][ni], g3[2][ni], a20, a21, a22, a23, b0, b1, sfa2, sfb1_pk[ni]);
                                detail::p24d_load_expand_b(smB3_c, col, kb_in, t, b0, b1);
                                ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(u0[0][ni], u1[0][ni], u2[0][ni], u3[0][ni], a00, a01, a02, a03, b0, b1, sfa0, sfb3_pk[ni]);
                                ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(u0[1][ni], u1[1][ni], u2[1][ni], u3[1][ni], a10, a11, a12, a13, b0, b1, sfa1, sfb3_pk[ni]);
                                ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(u0[2][ni], u1[2][ni], u2[2][ni], u3[2][ni], a20, a21, a22, a23, b0, b1, sfa2, sfb3_pk[ni]);
                            }
                        } else {
                            uint32_t a00, a01, a02, a03, a10 = 0, a11 = 0, a12 = 0, a13 = 0;
                            const int r0 = wm + 0 + a_lane_r; detail::p24d_ldmatrix_x4(a00, a01, a02, a03, &smA_c[r0 * 8 + (ac ^ (r0 & 7))]);
                            if (m_sub_act >= 2) {
                                const int r1 = wm + 16 + a_lane_r;
                                detail::p24d_ldmatrix_x4(a10, a11, a12, a13, &smA_c[r1 * 8 + (ac ^ (r1 & 7))]);
                            }
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                const int col = wn + ni * 8 + g;
                                uint32_t b0, b1;
                                detail::p24d_load_expand_b(smB1_c, col, kb_in, t, b0, b1);
                                ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(g0[0][ni], g1[0][ni], g2[0][ni], g3[0][ni], a00, a01, a02, a03, b0, b1, sfa0, sfb1_pk[ni]);
                                if (m_sub_act >= 2) ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(g0[1][ni], g1[1][ni], g2[1][ni], g3[1][ni], a10, a11, a12, a13, b0, b1, sfa1, sfb1_pk[ni]);
                                detail::p24d_load_expand_b(smB3_c, col, kb_in, t, b0, b1);
                                ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(u0[0][ni], u1[0][ni], u2[0][ni], u3[0][ni], a00, a01, a02, a03, b0, b1, sfa0, sfb3_pk[ni]);
                                if (m_sub_act >= 2) ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(u0[1][ni], u1[1][ni], u2[1][ni], u3[1][ni], a10, a11, a12, a13, b0, b1, sfa1, sfb3_pk[ni]);
                            }
                        }
                    };
                    compute_kb(std::integral_constant<int, 0>{});
                    compute_kb(std::integral_constant<int, 1>{});
                    compute_kb(std::integral_constant<int, 2>{});
                    compute_kb(std::integral_constant<int, 3>{});
                }
                ds41::prefill_tma::tma_fence_proxy_async_shared();
                detail::p24d_mbar_arrive(&sm.empty_mbar[st]);
            }

            asm volatile("barrier.sync 0, 512;\n" ::: "memory");
            const uint64_t ef   = detail::p24d_evict_first_pol();
            const int pair_base = sm.meta.e_start + m_off;
            const int sc_col    = (sm.meta.n0 + wn) >> 5;
            const int sc_stride = I_dim >> 5;
            auto stage_row = [&](int r, float (&v)[8], float am) {
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                if (r >= m_valid) return;
                const uint8_t sc = detail::p24d_ue8m0_from_amax_fp8(am);
                const float inv  = detail::p24d_ue8m0_to_inv_float(sc);
                uint8_t* dst = &sm.u.smOut[r * N_TILE + wn];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint16_t p = detail::p24d_pack_e4m3x2(v[ni * 2] * inv, v[ni * 2 + 1] * inv);
                    *reinterpret_cast<uint16_t*>(dst + ni * 8 + t * 2) = p;
                }
                if (t == 0) {
                    ds41::prefill_moe_tma::p18c_st_u8_pol(
                        act_scale + static_cast<size_t>(pair_base + r) * static_cast<size_t>(sc_stride) + sc_col, sc, ef);
                }
            };
            if (warp_active) {
                #pragma unroll
                for (int mi = 0; mi < 3; ++mi) if (mi < m_sub_act) {
                    const int r0 = wm + mi * 16 + g, r1 = r0 + 8;
                    const float rw0 = (r0 < m_valid) ? sm.sm_rw[r0] : 0.0f;
                    const float rw1 = (r1 < m_valid) ? sm.sm_rw[r1] : 0.0f;
                    float v0[8], am0 = 0.0f, v1[8], am1 = 0.0f;
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        v0[ni * 2 + 0] = ds41::prefill_moe_tma::p18c_exact1214_swiglu_rw(g0[mi][ni], u0[mi][ni], rw0);
                        v0[ni * 2 + 1] = ds41::prefill_moe_tma::p18c_exact1214_swiglu_rw(g1[mi][ni], u1[mi][ni], rw0);
                        am0 = fmaxf(am0, fmaxf(fabsf(v0[ni * 2 + 0]), fabsf(v0[ni * 2 + 1])));
                        v1[ni * 2 + 0] = ds41::prefill_moe_tma::p18c_exact1214_swiglu_rw(g2[mi][ni], u2[mi][ni], rw1);
                        v1[ni * 2 + 1] = ds41::prefill_moe_tma::p18c_exact1214_swiglu_rw(g3[mi][ni], u3[mi][ni], rw1);
                        am1 = fmaxf(am1, fmaxf(fabsf(v1[ni * 2 + 0]), fabsf(v1[ni * 2 + 1])));
                    }
                    stage_row(r0, v0, am0);
                    stage_row(r1, v1, am1);
                }
            }
            drain(m_off, m_valid, tile.has_next());
        }
    }
}

// ============================================================================
// 2D. 384T, 2x6 warps. Each warp has one, two or three 16x32 fragments.
//     Fastest for medium batch sizes M = 4096..11999 on GB10 sm_121a.
// ============================================================================
template <bool USE_GRID_CONST, int M_TILE = 96, bool FOUR_WAY = false, bool EXPERT_WAVE = false>
__global__ __launch_bounds__(384, 1)
void rt_prefill_moe_w1w3_p24d_384t_kernel(
    const __grid_constant__ CUtensorMap tmW1_all,
    const __grid_constant__ CUtensorMap tmW3_all,
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float*   __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_experts,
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
    const P24dWorkItem* __restrict__ work_items,
    const int32_t* __restrict__ d_num_work,
    const uint8_t* __restrict__ x_fp8_b,
    int ag_split_m,
    int ag_row_stride,
    RowSource<FOUR_WAY && EXPERT_WAVE> ag4 = {}
) {
    static_assert(M_TILE == 32 || M_TILE == 64 || M_TILE == 96);
    constexpr int M_SUB = M_TILE / 32;
    constexpr int N_TILE = 192, K_STEP = 128;
    constexpr uint32_t kTxBytes = 2u * static_cast<uint32_t>(N_TILE * (K_STEP / 2));

    const int wid = static_cast<int>(blockIdx.x);
    if (wid >= __ldg(d_num_work)) return;
    const P24dWorkItem it = work_items[wid];
    const int ei = static_cast<int>(it.ei);
    const int nt = static_cast<int>(it.nt);
    const int n0 = nt * N_TILE;
    if (n0 >= I_dim) return;
    const int n_valid = min(N_TILE, I_dim - n0);

    const int e_start = __ldg(expert_offs + ei);
    const int e_cnt   = __ldg(expert_offs + ei + 1) - e_start;
    if (P24dMTiles(it, e_cnt).first >= e_cnt) return;
    const int e       = __ldg(active_experts + ei);
    const int tid     = static_cast<int>(threadIdx.x);
    const int k_blks  = H >> 5;
    const int k_steps = H / K_STEP;

    if constexpr (!USE_GRID_CONST) {
        if (tid == 0) {
            if constexpr (EXPERT_WAVE) {
                detail::p24d_acquire_tmap(d_w1_tmaps + e);
                detail::p24d_acquire_tmap(d_w3_tmaps + e);
            }
            ds41::prefill_moe_tma::p18c_prefetch_tmap(d_w1_tmaps + e);
            ds41::prefill_moe_tma::p18c_prefetch_tmap(d_w3_tmaps + e);
        }
    }

    extern __shared__ __align__(128) uint8_t sm_raw[];
    auto& sm = *reinterpret_cast<Smem384<M_TILE>*>(sm_raw);
    if (tid == 0) {
        ds41::prefill_tma::tma_mbar_init(&sm.mbar[0], 1u);
        ds41::prefill_tma::tma_mbar_init(&sm.mbar[1], 1u);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    uint32_t ph0 = 0u, ph1 = 0u;
    #pragma unroll 1
    for (P24dMTiles tile(it, e_cnt); tile.m_off < e_cnt; tile.advance()) {
        const int m_off = tile.m_off;
        const int m_valid = min(M_TILE, e_cnt - m_off);
        if (tid < M_TILE) {
            const int32_t rid = (tid < m_valid) ? __ldg(expert_rows + e_start + m_off + tid) : -1;
            sm.sm_rw[tid] = (tid < m_valid) ? __ldg(pair_rw + e_start + m_off + tid) : 0.0f;
            if (rid >= 0) {
                if constexpr (FOUR_WAY && EXPERT_WAVE) {
                    const int s = rid >> ds41::tp2_prefill_tma::kJoinShift, r = rid & (ds41::tp2_prefill_tma::kJoinRows - 1);
                    sm.sm_xptr[tid]   = ag4.act[s]   + static_cast<size_t>(r) * static_cast<size_t>(H);
                    sm.sm_xscptr[tid] = ag4.scale[s] + static_cast<size_t>(r) * static_cast<size_t>(k_blks);
                } else if constexpr (FOUR_WAY) {
                    const uint8_t* xp = ag4.resolve(rid);
                    sm.sm_xptr[tid]   = xp;
                    sm.sm_xscptr[tid] = xp + H;
                } else if (!EXPERT_WAVE && ag_row_stride > 0) {
                    const uint8_t* xp = ds41::prefill_moe_tma::split_ag_row(
                        x_fp8, x_fp8_b, rid, ag_split_m, ag_row_stride);
                    sm.sm_xptr[tid]   = xp;
                    sm.sm_xscptr[tid] = xp + H;
                } else {
                    sm.sm_xptr[tid]   = x_fp8   + static_cast<size_t>(rid) * static_cast<size_t>(H);
                    sm.sm_xscptr[tid] = x_scale + static_cast<size_t>(rid) * static_cast<size_t>(k_blks);
                }
            } else {
                sm.sm_xptr[tid]   = nullptr;
                sm.sm_xscptr[tid] = nullptr;
            }
        }

        const bool is_s1 = (tid < N_TILE);
        const int sc_loc = is_s1 ? tid : (tid - N_TILE);
        detail::ScaleRowCompact ws;
        if constexpr (EXPERT_WAVE) {
            ws.init_slot(is_s1 ? w1_s_ptrs[e] : w3_s_ptrs[e], is_s1, n0 + sc_loc, k_blks, I_dim);
        } else {
            ws.init(is_s1 ? w1_s_ptrs[e] : w3_s_ptrs[e],
                    is_s1 ? (w1_o_ptrs ? w1_o_ptrs[e] : nullptr) : (w3_o_ptrs ? w3_o_ptrs[e] : nullptr),
                    n0 + sc_loc, k_blks, I_dim);
        }
        __syncthreads();

        const int a_lim = m_valid * 8;
        const uint8_t* xp0 = (tid < a_lim)       ? sm.sm_xptr[tid >> 3]         : nullptr;
        const uint8_t* xp1 = nullptr;
        if constexpr (M_TILE > 48) {
            if (tid + 384 < a_lim) xp1 = sm.sm_xptr[(tid + 384) >> 3];
        }
        const uint8_t* xsc = (tid < M_TILE)      ? sm.sm_xscptr[tid]            : nullptr;
        uint32_t xb0 = 0x7F7F7F7Fu, xb1 = 0x7F7F7F7Fu, xb2 = 0x7F7F7F7Fu, xb3 = 0x7F7F7F7Fu;

        const int n_tiles = (I_dim + N_TILE - 1) / N_TILE;
        const uint64_t ef    = detail::p24d_evict_first_pol();
        const uint64_t el    = detail::p24d_evict_last_pol();
        const uint64_t x_pol = (nt < n_tiles - 1) ? el : ef;
        const uint64_t w_pol = tile.evict_last() ? el : ef;
        const CUtensorMap* tm1 = USE_GRID_CONST ? &tmW1_all : (d_w1_tmaps + e);
        const CUtensorMap* tm3 = USE_GRID_CONST ? &tmW3_all : (d_w3_tmaps + e);
        const int y_base = USE_GRID_CONST ? (e * I_dim + n0) : n0;

        auto issue_stage = [&](auto st_tag, int ks) {
            constexpr int st = decltype(st_tag)::value;
            const int k0 = ks * K_STEP, kb0 = ks * 4;
            if (tid == 0) {
                ds41::prefill_tma::tma_mbar_arrive_expect_tx(&sm.mbar[st], kTxBytes);
                ds41::prefill_tma::tma_load_2d_hint(&sm.u.p.smB1[st][0],      tm1, k0 >> 1, y_base,      &sm.mbar[st], w_pol);
                ds41::prefill_tma::tma_load_2d_hint(&sm.u.p.smB1[st][96 * 4], tm1, k0 >> 1, y_base + 96, &sm.mbar[st], w_pol);
                ds41::prefill_tma::tma_load_2d_hint(&sm.u.p.smB3[st][0],      tm3, k0 >> 1, y_base,      &sm.mbar[st], w_pol);
                ds41::prefill_tma::tma_load_2d_hint(&sm.u.p.smB3[st][96 * 4], tm3, k0 >> 1, y_base + 96, &sm.mbar[st], w_pol);
            }
            uint4* dstA = &sm.u.p.smA[st][0];
            if (xp0) {
                const int r = tid >> 3, c = tid & 7;
                ds41::prefill_moe_tma::p18c_cp_async_16b_pol(&dstA[r * 8 + (c ^ (r & 7))], xp0 + k0 + c * 16, x_pol);
            }
            if (xp1) {
                const int u = tid + 384, r = u >> 3, c = u & 7;
                ds41::prefill_moe_tma::p18c_cp_async_16b_pol(&dstA[r * 8 + (c ^ (r & 7))], xp1 + k0 + c * 16, x_pol);
            }
            ds41::prefill_moe_tma::p18c_cp_async_commit();
            if (tid < M_TILE) {
                if (xsc) {
                    if ((k_blks & 15) == 0 && (reinterpret_cast<uintptr_t>(xsc) & 15u) == 0u) {
                        const int sub = ks & 3;
                        if (sub == 0) {
                            const uint4 v = __ldg(reinterpret_cast<const uint4*>(xsc + kb0));
                            xb0 = v.x; xb1 = v.y; xb2 = v.z; xb3 = v.w;
                        }
                        sm.smSFA[st][tid] = ds41::prefill_moe_tma::p18c_sel4(sub, xb0, xb1, xb2, xb3);
                    } else {
                        sm.smSFA[st][tid] = __ldg(reinterpret_cast<const uint32_t*>(xsc + kb0));
                    }
                } else {
                    sm.smSFA[st][tid] = 0x7F7F7F7Fu;
                }
            }
            const uint32_t pk = ws.load(ks);
            if (is_s1) sm.smSFB1[st][sc_loc] = pk;
            else       sm.smSFB3[st][sc_loc] = pk;
        };

        const int warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
        const int wm = (warp_id / 6) * (M_TILE / 2), wn = (warp_id % 6) * 32;
        const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
        const int m_sub_act = min(M_SUB, max(0, (m_valid - wm + 15) >> 4));
        const bool warp_active = (m_sub_act > 0) && (n0 + wn < I_dim);
        const bool warp_full   = (m_sub_act == 3);

        float g0[M_SUB][4], g1[M_SUB][4], g2[M_SUB][4], g3[M_SUB][4];
        float u0[M_SUB][4], u1[M_SUB][4], u2[M_SUB][4], u3[M_SUB][4];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                g0[mi][ni] = g1[mi][ni] = g2[mi][ni] = g3[mi][ni] = 0.0f;
                u0[mi][ni] = u1[mi][ni] = u2[mi][ni] = u3[mi][ni] = 0.0f;
            }
        }

        auto compute_st = [&](auto st_tag) {
            constexpr int st = decltype(st_tag)::value;
            if (!warp_active) return;
            const uint4* smA_c  = &sm.u.p.smA[st][0];
            const uint4* smB1_c = &sm.u.p.smB1[st][0];
            const uint4* smB3_c = &sm.u.p.smB3[st][0];
            const uint32_t sfa0 = sm.smSFA[st][(t & 1) ? (wm + 0  + g + 8) : (wm + 0  + g)];
            [[maybe_unused]] const uint32_t sfa1 = M_SUB < 2 ? 0u : sm.smSFA[st][(t & 1) ? (wm + 16 + g + 8) : (wm + 16 + g)];
            [[maybe_unused]] const uint32_t sfa2 = M_SUB < 3 ? 0u : sm.smSFA[st][(t & 1) ? (wm + 32 + g + 8) : (wm + 32 + g)];
            uint32_t sfb1_pk[4], sfb3_pk[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                sfb1_pk[ni] = sm.smSFB1[st][wn + ni * 8 + g];
                sfb3_pk[ni] = sm.smSFB3[st][wn + ni * 8 + g];
            }
            auto compute_kb = [&](auto kb_tag) {
                constexpr int kb_in = decltype(kb_tag)::value;
                const int ac = kb_in * 2 + a_lane_c;
                if constexpr (M_SUB == 3) {
                  if (warp_full) {
                    uint32_t a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23;
                    const int r0 = wm + 0  + a_lane_r; detail::p24d_ldmatrix_x4(a00, a01, a02, a03, &smA_c[r0 * 8 + (ac ^ (r0 & 7))]);
                    const int r1 = wm + 16 + a_lane_r; detail::p24d_ldmatrix_x4(a10, a11, a12, a13, &smA_c[r1 * 8 + (ac ^ (r1 & 7))]);
                    const int r2 = wm + 32 + a_lane_r; detail::p24d_ldmatrix_x4(a20, a21, a22, a23, &smA_c[r2 * 8 + (ac ^ (r2 & 7))]);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int col = wn + ni * 8 + g;
                        uint32_t b0, b1;
                        detail::p24d_load_expand_b(smB1_c, col, kb_in, t, b0, b1);
                        ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(g0[0][ni], g1[0][ni], g2[0][ni], g3[0][ni], a00, a01, a02, a03, b0, b1, sfa0, sfb1_pk[ni]);
                        ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(g0[1][ni], g1[1][ni], g2[1][ni], g3[1][ni], a10, a11, a12, a13, b0, b1, sfa1, sfb1_pk[ni]);
                        ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(g0[2][ni], g1[2][ni], g2[2][ni], g3[2][ni], a20, a21, a22, a23, b0, b1, sfa2, sfb1_pk[ni]);
                        detail::p24d_load_expand_b(smB3_c, col, kb_in, t, b0, b1);
                        ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(u0[0][ni], u1[0][ni], u2[0][ni], u3[0][ni], a00, a01, a02, a03, b0, b1, sfa0, sfb3_pk[ni]);
                        ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(u0[1][ni], u1[1][ni], u2[1][ni], u3[1][ni], a10, a11, a12, a13, b0, b1, sfa1, sfb3_pk[ni]);
                        ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(u0[2][ni], u1[2][ni], u2[2][ni], u3[2][ni], a20, a21, a22, a23, b0, b1, sfa2, sfb3_pk[ni]);
                    }
                    return;
                  }
                }
                {
                    uint32_t a00, a01, a02, a03;
                    [[maybe_unused]] uint32_t a10 = 0, a11 = 0, a12 = 0, a13 = 0;
                    const int r0 = wm + 0 + a_lane_r; detail::p24d_ldmatrix_x4(a00, a01, a02, a03, &smA_c[r0 * 8 + (ac ^ (r0 & 7))]);
                    if constexpr (M_SUB >= 2) if (m_sub_act >= 2) {
                        const int r1 = wm + 16 + a_lane_r;
                        detail::p24d_ldmatrix_x4(a10, a11, a12, a13, &smA_c[r1 * 8 + (ac ^ (r1 & 7))]);
                    }
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int col = wn + ni * 8 + g;
                        uint32_t b0, b1;
                        detail::p24d_load_expand_b(smB1_c, col, kb_in, t, b0, b1);
                        ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(g0[0][ni], g1[0][ni], g2[0][ni], g3[0][ni], a00, a01, a02, a03, b0, b1, sfa0, sfb1_pk[ni]);
                        if constexpr (M_SUB >= 2) if (m_sub_act >= 2) ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(g0[1][ni], g1[1][ni], g2[1][ni], g3[1][ni], a10, a11, a12, a13, b0, b1, sfa1, sfb1_pk[ni]);
                        detail::p24d_load_expand_b(smB3_c, col, kb_in, t, b0, b1);
                        ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(u0[0][ni], u1[0][ni], u2[0][ni], u3[0][ni], a00, a01, a02, a03, b0, b1, sfa0, sfb3_pk[ni]);
                        if constexpr (M_SUB >= 2) if (m_sub_act >= 2) ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(u0[1][ni], u1[1][ni], u2[1][ni], u3[1][ni], a10, a11, a12, a13, b0, b1, sfa1, sfb3_pk[ni]);
                    }
                }
            };
            compute_kb(std::integral_constant<int, 0>{});
            compute_kb(std::integral_constant<int, 1>{});
            compute_kb(std::integral_constant<int, 2>{});
            compute_kb(std::integral_constant<int, 3>{});
        };

        issue_stage(std::integral_constant<int, 0>{}, 0);
        ds41::prefill_moe_tma::p18c_cp_async_wait0();
        ds41::prefill_tma::tma_mbar_wait(&sm.mbar[0], ph0);
        ph0 ^= 1u;
        __syncthreads();
        #pragma unroll 1
        for (int ks = 0; ks < k_steps; ks += 2) {
            if (ks + 1 < k_steps) issue_stage(std::integral_constant<int, 1>{}, ks + 1);
            compute_st(std::integral_constant<int, 0>{});
            if (ks + 1 < k_steps) {
                ds41::prefill_moe_tma::p18c_cp_async_wait0();
                ds41::prefill_tma::tma_mbar_wait(&sm.mbar[1], ph1);
                ph1 ^= 1u;
                ds41::prefill_tma::tma_fence_proxy_async_shared();
                __syncthreads();
                if (ks + 2 < k_steps) issue_stage(std::integral_constant<int, 0>{}, ks + 2);
                compute_st(std::integral_constant<int, 1>{});
                if (ks + 2 < k_steps) {
                    ds41::prefill_moe_tma::p18c_cp_async_wait0();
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
        __syncthreads();
        auto stage_row = [&](int r, float (&v)[8], float am) {
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
            if (r >= m_valid) return;
            const uint8_t sc = detail::p24d_ue8m0_from_amax_fp8(am);
            const float inv  = detail::p24d_ue8m0_to_inv_float(sc);
            uint8_t* dst = &sm.u.smOut[r * N_TILE + wn];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint16_t p = detail::p24d_pack_e4m3x2(v[ni * 2] * inv, v[ni * 2 + 1] * inv);
                *reinterpret_cast<uint16_t*>(dst + ni * 8 + t * 2) = p;
            }
            if (t == 0) {
                ds41::prefill_moe_tma::p18c_st_u8_pol(
                    act_scale + static_cast<size_t>(pair_base + r) * static_cast<size_t>(sc_stride) + sc_col, sc, ef);
            }
        };
        if (warp_active) {
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) if (mi < m_sub_act) {
                const int r0 = wm + mi * 16 + g, r1 = r0 + 8;
                const float rw0 = (r0 < m_valid) ? sm.sm_rw[r0] : 0.0f;
                const float rw1 = (r1 < m_valid) ? sm.sm_rw[r1] : 0.0f;
                float v0[8], am0 = 0.0f, v1[8], am1 = 0.0f;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    v0[ni * 2 + 0] = ds41::prefill_moe_tma::p18c_exact1214_swiglu_rw(g0[mi][ni], u0[mi][ni], rw0);
                    v0[ni * 2 + 1] = ds41::prefill_moe_tma::p18c_exact1214_swiglu_rw(g1[mi][ni], u1[mi][ni], rw0);
                    am0 = fmaxf(am0, fmaxf(fabsf(v0[ni * 2 + 0]), fabsf(v0[ni * 2 + 1])));
                    v1[ni * 2 + 0] = ds41::prefill_moe_tma::p18c_exact1214_swiglu_rw(g2[mi][ni], u2[mi][ni], rw1);
                    v1[ni * 2 + 1] = ds41::prefill_moe_tma::p18c_exact1214_swiglu_rw(g3[mi][ni], u3[mi][ni], rw1);
                    am1 = fmaxf(am1, fmaxf(fabsf(v1[ni * 2 + 0]), fabsf(v1[ni * 2 + 1])));
                }
                stage_row(r0, v0, am0);
                stage_row(r1, v1, am1);
            }
        }
        __syncthreads();
        const int u4_per_row = n_valid >> 4;
        const int tot_u4 = m_valid * u4_per_row;
        for (int u = tid; u < tot_u4; u += 384) {
            const int mr = u / u4_per_row, c16 = u - mr * u4_per_row;
            detail::p24d_st_u4_pol(
                reinterpret_cast<uint4*>(act_fp8 + static_cast<size_t>(pair_base + mr) * static_cast<size_t>(I_dim) + n0) + c16,
                reinterpret_cast<const uint4*>(sm.u.smOut + mr * N_TILE)[c16], ef);
        }
        if (tile.has_next()) {
            ds41::prefill_tma::tma_fence_proxy_async_shared();
            __syncthreads(); // smOut aliases the next tile's staging buffers.
        }
    }
}

// ============================================================================
// 2E. Kernel Attribute Registration & Host Launch Wrapper
// ============================================================================
inline bool init_prefill_w1w3_p24d_kernel_attributes() noexcept {
    constexpr int kSmemWs   = static_cast<int>(sizeof(SmemW1W3P24dWs));
    constexpr int kSmem384t = static_cast<int>(sizeof(SmemW1W3P24d384t));
    bool ok = true;
    auto reg = [&](auto fn, int bytes) noexcept {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            ok = false;
        }
    };
    reg(rt_prefill_moe_w1w3_p24d_ws_kernel<false>,   kSmemWs);
    reg(rt_prefill_moe_w1w3_p24d_ws_kernel<true>,    kSmemWs);
    reg(rt_prefill_moe_w1w3_p24d_ws_kernel<false, true>, kSmemWs);
    reg(rt_prefill_moe_w1w3_p24d_ws_kernel<true, true>,  kSmemWs);
    reg(rt_prefill_moe_w1w3_p24d_384t_kernel<false>, kSmem384t);
    reg(rt_prefill_moe_w1w3_p24d_384t_kernel<true>,  kSmem384t);
    reg(rt_prefill_moe_w1w3_p24d_ws_kernel<false, false, true>, kSmemWs);
    reg(rt_prefill_moe_w1w3_p24d_ws_kernel<true,  false, true>, kSmemWs);
    reg(rt_prefill_moe_w1w3_p24d_ws_kernel<false, true,  true>, kSmemWs);
    reg(rt_prefill_moe_w1w3_p24d_ws_kernel<true,  true,  true>, kSmemWs);
    reg(rt_prefill_moe_w1w3_p24d_384t_kernel<false, 96, true>,  kSmem384t);
    reg(rt_prefill_moe_w1w3_p24d_384t_kernel<true,  96, true>,  kSmem384t);
    reg(rt_prefill_moe_w1w3_p24d_ws_kernel<false, false, false, true>, kSmemWs);
    reg(rt_prefill_moe_w1w3_p24d_384t_kernel<false, 96, false, true>,  kSmem384t);
    auto init_small = [&](auto rows) {
        constexpr int R = decltype(rows)::value;
        reg(rt_prefill_moe_w1w3_p24d_384t_kernel<true, R>, static_cast<int>(sizeof(Smem384<R>)));
        reg(rt_prefill_moe_w1w3_p24d_384t_kernel<false, R>, static_cast<int>(sizeof(Smem384<R>)));
        reg(rt_prefill_moe_w1w3_p24d_384t_kernel<true, R, true>, static_cast<int>(sizeof(Smem384<R>)));
        reg(rt_prefill_moe_w1w3_p24d_384t_kernel<false, R, true>, static_cast<int>(sizeof(Smem384<R>)));
    };
    init_small(std::integral_constant<int, 32>{});
    init_small(std::integral_constant<int, 64>{});
    return ok;
}

// The kernels of a joined launch. Only the expert offload of one and two ranks has them, so they do not count for the
// readiness of the others above.
inline cudaError_t init_prefill_w1w3_joined_kernel_attributes() noexcept {
    const auto set = [](auto fn, size_t bytes) {
        return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
    };
    const cudaError_t err = set(rt_prefill_moe_w1w3_p24d_ws_kernel<false, false, true, true>, sizeof(SmemW1W3P24dWs));
    return err != cudaSuccess ? err : set(rt_prefill_moe_w1w3_p24d_384t_kernel<false, 96, true, true>, sizeof(SmemW1W3P24d384t));
}

// `wave_blocks` > 0: the CSR is one expert wave of a chunk with at most this many work items, see EXPERT_WAVE.
// `joined`: the wave has the rows of several chunks, x_fp8 and x_scale are not read.
inline void launch_prefill_moe_w1w3_p24d(
    const uint8_t* x_fp8,
    const uint8_t* x_scale,
    const int32_t* expert_rows,
    const float*   pair_rw,
    const int32_t* expert_offs,
    const int32_t* active_experts,
    const int32_t* d_num_active,
    void*          d_work_items_buf,
    int32_t*       d_num_work,
    int            work_cap,
    int            M,
    const void*    d_w1_tmaps,
    const uint8_t* const* w1_s_ptrs,
    const uint32_t* const* w1_o_ptrs,
    const void*    d_w3_tmaps,
    const uint8_t* const* w3_s_ptrs,
    const uint32_t* const* w3_o_ptrs,
    const uint8_t (&w1_stack_tmap_bytes)[128],
    const uint8_t (&w3_stack_tmap_bytes)[128],
    bool           w1w3_stack_valid,
    uint8_t*       act_fp8,
    uint8_t*       act_scale,
    int            H,
    int            I_rank,
    cudaStream_t   stream,
    const uint8_t* x_fp8_b = nullptr,
    int            ag_split_m = 0,
    int            ag_row_stride = 0,
    int            ws_mode_override = -2,
    bool           work_ready = false,
    bool           request_sized = false,
    int            sparse_cutoff = -1,
    bool           prime_tma = false,
    bool           request_p43a = env_w1w3_p43a(),
    int            wave_blocks = 0,
    const ds41::tp2_prefill_tma::JoinedRows* joined = nullptr
) noexcept {
    const int n_tiles = compute_n_tiles_192(I_rank);
    const int group = env_w1w3_p24d_grp();
    const bool reuse = sparse_cutoff < 0 && env_p24d_mtile_reuse();
    const bool sized = use_sized_queues(M, I_rank, work_cap, reuse, request_sized);
    const bool p43a = request_p43a && use_p43a(M, H, I_rank, reuse, group, sparse_cutoff,
                                               wave_blocks > 0 ? kW1W3P24dMinMForce : kP43aMinM);
    const int chunk_limit = reuse ? ds41::kNumRoutedExperts * n_tiles
                                  : compute_max_work_items(M, I_rank, ds41::kNumRoutedExperts, group);
    const int limit = wave_blocks > 0 && wave_blocks < chunk_limit ? wave_blocks : chunk_limit;
    const int max_work = !sized ? (limit < work_cap ? limit : work_cap)
                         : p43a ? p43a_sized_blocks(M, n_tiles, limit)
                                : p41h::sized_main_blocks(M, n_tiles, limit);
    auto* witems = static_cast<P24dWorkItem*>(d_work_items_buf);
    if (!work_ready) {
        ds41::prefill_moe::with_tile_width_all(I_rank, [&](auto w) {
            rt_p24d_build_work_96_kernel<decltype(w)::value><<<1, ds41::kNumRoutedExperts, 0, stream>>>(
                expert_offs, d_num_active, n_tiles, sized ? work_cap : max_work, reuse, witems, d_num_work,
                sized, sparse_cutoff, nullptr, nullptr, nullptr, group, p43a);
        });
    }

    const bool use_stack = w1w3_stack_valid && ((I_rank % 96) == 0);
    CUtensorMap tm1{}, tm3{};
    if (use_stack) {
        std::memcpy(&tm1, w1_stack_tmap_bytes, sizeof(CUtensorMap));
        std::memcpy(&tm3, w3_stack_tmap_bytes, sizeof(CUtensorMap));
    }
    const auto* tm1_dev = static_cast<const CUtensorMap*>(d_w1_tmaps);
    const auto* tm3_dev = static_cast<const CUtensorMap*>(d_w3_tmaps);

    if (sized) {
        auto launch_tail = [&](auto rows, auto stack) {
            constexpr int R = decltype(rows)::value;
            const int stride = p37b::tail_stride(n_tiles);
            const int blocks = p37b::ced_grid_blocks(M, n_tiles, R, sparse_cutoff, stride - 1);
            if (!blocks) return;
            const auto* base = witems + work_cap - (R / 32) * stride;
            rt_prefill_moe_w1w3_p24d_384t_kernel<decltype(stack)::value, R>
                <<<blocks, 384, sizeof(Smem384<R>), stream>>>(
                    tm1, tm3, x_fp8, x_scale, expert_rows, pair_rw, expert_offs, active_experts,
                    tm1_dev, w1_s_ptrs, w1_o_ptrs, tm3_dev, w3_s_ptrs, w3_o_ptrs,
                    act_fp8, act_scale, H, I_rank, base + 1, &base->m_off,
                    x_fp8_b, ag_split_m, ag_row_stride);
        };
        auto tails = [&](auto stack) {
            launch_tail(std::integral_constant<int, 32>{}, stack);
            launch_tail(std::integral_constant<int, 64>{}, stack);
        };
        if (use_stack) tails(std::true_type{});
        else tails(std::false_type{});
    }
    const int ws_mode = (ws_mode_override == -2) ? env_w1w3_p24d_ws_mode() : ws_mode_override;
    const bool use_ws = should_use_ws_variant(M, ws_mode);
    if (use_ws) {
        constexpr size_t kSmem = sizeof(SmemW1W3P24dWs);
        auto launch_ws = [&](auto stack, auto prime, auto rewritten, auto... rows) {
            rt_prefill_moe_w1w3_p24d_ws_kernel<decltype(stack)::value, decltype(prime)::value, sizeof...(rows) != 0, decltype(rewritten)::value>
                <<<max_work, 512, kSmem, stream>>>(
                    tm1, tm3, x_fp8, x_scale, expert_rows, pair_rw, expert_offs, active_experts,
                    tm1_dev, w1_s_ptrs, w1_o_ptrs, tm3_dev, w3_s_ptrs, w3_o_ptrs,
                    act_fp8, act_scale, H, I_rank, witems, d_num_work,
                    x_fp8_b, ag_split_m, ag_row_stride, rows...);
        };
        auto dispatch = [&](auto stack) {
            if (prime_tma && !reuse) launch_ws(stack, std::true_type{}, std::false_type{});
            else launch_ws(stack, std::false_type{}, std::false_type{});
        };
        if (joined) launch_ws(std::false_type{}, std::false_type{}, std::true_type{}, *joined);
        else if (wave_blocks > 0) launch_ws(std::false_type{}, std::false_type{}, std::true_type{});
        else if (use_stack) dispatch(std::true_type{});
        else dispatch(std::false_type{});
    } else {
        constexpr size_t kSmem = sizeof(SmemW1W3P24d384t);
        auto launch_384t = [&](auto stack, auto rewritten, auto... rows) {
            rt_prefill_moe_w1w3_p24d_384t_kernel<decltype(stack)::value, 96, sizeof...(rows) != 0, decltype(rewritten)::value>
                <<<max_work, 384, kSmem, stream>>>(
                    tm1, tm3, x_fp8, x_scale, expert_rows, pair_rw, expert_offs, active_experts,
                    tm1_dev, w1_s_ptrs, w1_o_ptrs, tm3_dev, w3_s_ptrs, w3_o_ptrs,
                    act_fp8, act_scale, H, I_rank, witems, d_num_work,
                    x_fp8_b, ag_split_m, ag_row_stride, rows...);
        };
        if (joined) launch_384t(std::false_type{}, std::true_type{}, *joined);
        else if (wave_blocks > 0) launch_384t(std::false_type{}, std::true_type{});
        else if (use_stack) launch_384t(std::true_type{}, std::false_type{});
        else launch_384t(std::false_type{}, std::false_type{});
    }
}

inline cudaError_t launch_prefill_moe_w1w3_p24d_4way(
    const ds41::paired_32k::AgSplit4& ag4,
    const int32_t* expert_rows,
    const float*   pair_rw,
    const int32_t* expert_offs,
    const int32_t* active_experts,
    const int32_t* d_num_active,
    void*          d_work_items_buf,
    int32_t*       d_num_work,
    int            work_cap,
    int            M,
    const void*    d_w1_tmaps,
    const uint8_t* const* w1_s_ptrs,
    const uint32_t* const* w1_o_ptrs,
    const void*    d_w3_tmaps,
    const uint8_t* const* w3_s_ptrs,
    const uint32_t* const* w3_o_ptrs,
    const uint8_t (&w1_stack_tmap_bytes)[128],
    const uint8_t (&w3_stack_tmap_bytes)[128],
    bool           w1w3_stack_valid,
    uint8_t*       act_fp8,
    uint8_t*       act_scale,
    int            H,
    int            I_rank,
    cudaStream_t   stream,
    int            ws_mode_override = -2,
    bool           work_ready = true,
    bool           request_sized = false,
    bool           prime_tma = false,
    bool           request_p43a = env_w1w3_p43a()
) noexcept {
    const int n_tiles = compute_n_tiles_192(I_rank);
    const int group = env_w1w3_p24d_grp();
    const bool reuse = env_p24d_mtile_reuse();
    const bool sized = use_sized_queues(M, I_rank, work_cap, reuse, request_sized);
    const bool p43a = request_p43a && use_p43a(M, H, I_rank, reuse, group, -1);
    const int limit = reuse ? ds41::kNumRoutedExperts * n_tiles
                            : compute_max_work_items(M, I_rank, ds41::kNumRoutedExperts, group);
    const int max_work = !sized ? (limit < work_cap ? limit : work_cap)
                         : p43a ? p43a_sized_blocks(M, n_tiles, limit)
                                : p41h::sized_main_blocks(M, n_tiles, limit);
    auto* witems = static_cast<P24dWorkItem*>(d_work_items_buf);
    cudaError_t lerr = cudaSuccess;
    if (!work_ready) {
        ds41::prefill_moe::with_tile_width_all(I_rank, [&](auto w) {
            rt_p24d_build_work_96_kernel<decltype(w)::value><<<1, ds41::kNumRoutedExperts, 0, stream>>>(
                expert_offs, d_num_active, n_tiles, sized ? work_cap : max_work, reuse, witems, d_num_work,
                sized, -1, nullptr, nullptr, nullptr, group, p43a);
        });
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
    }

    const bool use_stack = w1w3_stack_valid && ((I_rank % 96) == 0);
    CUtensorMap tm1{}, tm3{};
    if (use_stack) {
        std::memcpy(&tm1, w1_stack_tmap_bytes, sizeof(CUtensorMap));
        std::memcpy(&tm3, w3_stack_tmap_bytes, sizeof(CUtensorMap));
    }
    const auto* tm1_dev = static_cast<const CUtensorMap*>(d_w1_tmaps);
    const auto* tm3_dev = static_cast<const CUtensorMap*>(d_w3_tmaps);

    if (sized) {
        auto launch_tail = [&](auto rows, auto stack) -> cudaError_t {
            constexpr int R = decltype(rows)::value;
            const int stride = p37b::tail_stride(n_tiles);
            const int blocks = p37b::ced_grid_blocks(M, n_tiles, R, -1, stride - 1);
            if (!blocks) return cudaSuccess;
            const auto* base = witems + work_cap - (R / 32) * stride;
            rt_prefill_moe_w1w3_p24d_384t_kernel<decltype(stack)::value, R, true>
                <<<blocks, 384, sizeof(Smem384<R>), stream>>>(
                    tm1, tm3, ag4.ptr[0], ag4.ptr[0] + H, expert_rows, pair_rw, expert_offs, active_experts,
                    tm1_dev, w1_s_ptrs, w1_o_ptrs, tm3_dev, w3_s_ptrs, w3_o_ptrs,
                    act_fp8, act_scale, H, I_rank, base + 1, &base->m_off,
                    ag4.ptr[1], ag4.off[0], ag4.stride, ag4);
            return cudaGetLastError();
        };
        auto tails = [&](auto stack) -> cudaError_t {
            cudaError_t terr = launch_tail(std::integral_constant<int, 32>{}, stack);
            if (terr != cudaSuccess) return terr;
            return launch_tail(std::integral_constant<int, 64>{}, stack);
        };
        lerr = use_stack ? tails(std::true_type{}) : tails(std::false_type{});
        if (lerr != cudaSuccess) return lerr;
    }
    const int ws_mode = (ws_mode_override == -2) ? env_w1w3_p24d_ws_mode() : ws_mode_override;
    const bool use_ws = should_use_ws_variant(M, ws_mode);
    if (use_ws) {
        constexpr size_t kSmem = sizeof(SmemW1W3P24dWs);
        auto launch_ws = [&](auto stack, auto prime) {
            rt_prefill_moe_w1w3_p24d_ws_kernel<decltype(stack)::value, decltype(prime)::value, true>
                <<<max_work, 512, kSmem, stream>>>(
                    tm1, tm3, ag4.ptr[0], ag4.ptr[0] + H, expert_rows, pair_rw, expert_offs, active_experts,
                    tm1_dev, w1_s_ptrs, w1_o_ptrs, tm3_dev, w3_s_ptrs, w3_o_ptrs,
                    act_fp8, act_scale, H, I_rank, witems, d_num_work,
                    ag4.ptr[1], ag4.off[0], ag4.stride, ag4);
        };
        auto dispatch = [&](auto stack) {
            if (prime_tma && !reuse) launch_ws(stack, std::true_type{});
            else launch_ws(stack, std::false_type{});
        };
        if (use_stack) dispatch(std::true_type{});
        else dispatch(std::false_type{});
    } else {
        constexpr size_t kSmem = sizeof(SmemW1W3P24d384t);
        if (use_stack) {
            rt_prefill_moe_w1w3_p24d_384t_kernel<true, 96, true><<<max_work, 384, kSmem, stream>>>(
                tm1, tm3, ag4.ptr[0], ag4.ptr[0] + H, expert_rows, pair_rw, expert_offs, active_experts,
                tm1_dev, w1_s_ptrs, w1_o_ptrs, tm3_dev, w3_s_ptrs, w3_o_ptrs,
                act_fp8, act_scale, H, I_rank, witems, d_num_work,
                ag4.ptr[1], ag4.off[0], ag4.stride, ag4);
        } else {
            rt_prefill_moe_w1w3_p24d_384t_kernel<false, 96, true><<<max_work, 384, kSmem, stream>>>(
                tm1, tm3, ag4.ptr[0], ag4.ptr[0] + H, expert_rows, pair_rw, expert_offs, active_experts,
                tm1_dev, w1_s_ptrs, w1_o_ptrs, tm3_dev, w3_s_ptrs, w3_o_ptrs,
                act_fp8, act_scale, H, I_rank, witems, d_num_work,
                ag4.ptr[1], ag4.off[0], ag4.stride, ag4);
        }
    }
    return cudaGetLastError();
}

#endif // __CUDACC__

} // namespace ds41::prefill_w1w3_p24d
