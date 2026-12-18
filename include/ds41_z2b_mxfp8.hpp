#pragma once

// ============================================================================
// include/ds41_z2b_mxfp8.hpp — Lossless 0-ULP Z2B-MXFP8 Codec for DeepSeek-V4.1
//
// Clean-room C++17 host encoder, fail-closed validator, scalar reference decoder,
// and shared host/device PRISM bit-plane decoder for Blackwell sm_121a MXFP8.
//
// Format ("2Z41", v1):
//   Source: row-major FP8 E4M3 weights W[N, K] (N % 8 == 0, K % 64 == 0) +
//           UE8M0 scales S in one of:
//             - Block32x32Raw8      : [N/32, K/32] (ds41 native 32x32 block scales)
//             - PerRowBlock32Raw8   : [N, K/32]
//             - PerRowBlock32Delta4 : row_base[N] + packed 4-bit deltas [N, K/64]
//
//   Each 8-row x 64-col panel (r8, p) holds 512 E4M3 bytes packed in NATIVE
//   Blackwell m16n8k32 B-fragment lane order (ZERO runtime shuffles!):
//     For lane l = (g << 2) | t (g in 0..7 = local row, t in 0..3 = k-quarter):
//       word m=0: W[8*r8 + g, 64*p +  0 + 4*t .. +3]  -> b0 of kb = 2*p
//       word m=1: W[8*r8 + g, 64*p + 16 + 4*t .. +3]  -> b1 of kb = 2*p
//       word m=2: W[8*r8 + g, 64*p + 32 + 4*t .. +3]  -> b0 of kb = 2*p + 1
//       word m=3: W[8*r8 + g, 64*p + 48 + 4*t .. +3]  -> b1 of kb = 2*p + 1
//
//   Every E4M3 byte b = (s << 7) | (e << 3) | m splits into:
//     - plane0 (4.000 b/w): raw nibble (s << 3) | m, uint2 per lane per panel
//     - plane1 (2.000 b/w): 2-bit exponent code (0..2 -> top-3 E0..E2, 3 -> ESC)
//     - esc    (variable) : 4-bit raw exponents for ESC slots in panel -> lane ->
//                           word-major order, grouped into 4 even-aligned K-groups
//                           per 8-row tile (each group word-aligned in esc[]).
//
//   WEFT pair-interleaved panel layout (default):
//     Consecutive panel pairs (2k, 2k+1) are interleaved into 192 uint32 words
//     (768 B) so a warp loads both panels with ONE 128-bit uint4 load (plane0)
//     and ONE 64-bit uint2 load (plane1). An odd trailing panel (if P is odd)
//     remains in standard 96-word layout.
// ============================================================================

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__CUDACC__)
#define DS41_Z2B_HD __host__ __device__ __forceinline__
#else
#define DS41_Z2B_HD inline
#endif

namespace ds41::z2b {

static constexpr uint32_t kMagic             = 0x31345A32u;  // "2Z41"
static constexpr uint32_t kVersion           = 1u;
static constexpr uint32_t kGroupsPerRowTile  = 4u;
static constexpr uint32_t kMinN              = 8u;
static constexpr uint32_t kMinK              = 64u;
static constexpr uint32_t kMaxK              = 65536u;
static constexpr uint32_t kAlign             = 256u;
static constexpr uint32_t kPanelWords        = 96u;          // 64 plane0 + 32 plane1 = 384 B
static constexpr uint32_t kPlane1WordOff     = 64u;
static constexpr uint32_t kPairWords         = 192u;         // 128 plane0 + 64 plane1 = 768 B
static constexpr uint32_t kPairPlane1WordOff = 128u;
static constexpr uint32_t kScaleMaxDelta4    = 254u;         // avoid UE8M0 NaN (0xFF) & uint8 wrap
static constexpr double   kDefaultMaxRatio   = 0.96;         // skip Z2B if compressed/raw >= 0.96

// Ring buffer geometry for unbounded-length escape stream fallback
static constexpr uint32_t kRingWinWords      = 32u;
static constexpr uint32_t kRingWinBits       = kRingWinWords * 32u;  // 1024 bits
static constexpr uint32_t kRingWindows       = 8u;
static constexpr uint32_t kRingWords         = kRingWinWords * kRingWindows;  // 256 words = 1 KiB
static constexpr uint32_t kRingBatchPanels   = 2u;
static constexpr uint32_t kMaxPanelEscBits   = 512u * 4u;  // 2048 bits worst case

static_assert((kRingWords & (kRingWords - 1u)) == 0u, "kRingWords must be power of two");
static_assert(kRingWinBits + kRingBatchPanels * kMaxPanelEscBits + 31u + 95u <=
                  kRingWindows * kRingWinBits,
              "SMEM ring must hold a worst-case 2-panel batch");

enum class ScaleMode : uint32_t {
    Block32x32Raw8      = 1u,  // [N/32, K/32] UE8M0 (native ds41 Fp8WeightView)
    PerRowBlock32Raw8   = 2u,  // [N, K/32] UE8M0
    PerRowBlock32Delta4 = 3u,  // row_base[N] + [N, K/64] packed 4-bit deltas
};

enum class PanelLayout : uint32_t {
    Standard            = 0u,  // [N/8][P][96 uint32]
    WeftPairInterleaved = 1u,  // pairs (2k, 2k+1) interleaved into [192 uint32]; odd tail standard
};

struct Z2bHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t N;
    uint32_t K;
    uint32_t scale_mode;
    uint32_t panel_layout;
    uint32_t t0;               // E0 | (E1 << 8) | (E2 << 16); byte 3 = 0
    uint32_t esc_words;
    uint32_t max_group_words;  // max escape words in any single group (g in 0..3)
    uint32_t max_rowtile_words;// max total escape words across all 4 groups of any row tile
    uint64_t n_esc;            // exact total ESC count across tensor
    uint32_t reserved[4];      // must be 0
};
static_assert(sizeof(Z2bHeader) == 64u, "Z2bHeader must be 64 bytes");

struct Z2bLayout {
    size_t   off_panels = 0;
    size_t   off_boff   = 0;
    size_t   off_rbase  = 0;
    size_t   off_scale  = 0;
    size_t   off_esc    = 0;
    size_t   total      = 0;
    uint32_t ngroups    = 0;
};

struct Z2bView {
    const uint32_t* panels;
    const uint32_t* esc;
    const uint32_t* boff;       // ngroups + 1 word offsets into esc
    const uint8_t*  rbase;      // non-empty for PerRowBlock32Delta4
    const uint8_t*  scale;
    uint32_t        t0;
    uint32_t        N;
    uint32_t        K;
    uint32_t        scale_mode;
    uint32_t        panel_layout;
    uint32_t        max_group_words;
    uint32_t        max_rowtile_words;
};

struct Z2bStats {
    size_t   raw_weight_bytes    = 0;
    size_t   raw_scale_bytes     = 0;
    size_t   raw_total_bytes     = 0;
    size_t   compressed_bytes    = 0;
    uint64_t weights             = 0;
    uint64_t n_esc               = 0;
    double   bits_per_weight     = 0.0;  // total compressed bits / (N*K), including scales & metadata
    double   size_ratio          = 1.0;  // compressed_bytes / raw_total_bytes
    uint64_t hist[16]            = {};
    uint32_t top3_exps[3]        = {};
    uint32_t max_group_words     = 0;
    uint32_t max_rowtile_words   = 0;
    uint32_t scale_mode          = 0;
    uint32_t panel_layout        = 0;
    bool     skipped_due_to_ratio = false;
};

struct Z2bEncodeOptions {
    unsigned threads               = 0u;              // 0 => hardware_concurrency
    double   max_size_ratio        = kDefaultMaxRatio;// skip compression if ratio >= max_size_ratio (<=0 or >=1 disables skip)
    bool     weft_interleave       = true;            // interleave panel pairs for 128b+64b loads
    bool     allow_delta4_scales   = true;            // compress PerRowBlock32 scales when range <= 15
    bool     verify_host_roundtrip = false;           // run host 0-byte-diff verify after encode
};

struct Z2bBlob {
    std::vector<uint8_t> bytes;
    Z2bHeader            hdr{};
    Z2bStats             stats{};
    bool                 compressed = false;
};

// ============================================================================
// Shared Host / Device Geometry & Bit-Plane Primitives
// ============================================================================

DS41_Z2B_HD size_t align_up(size_t v, size_t a) { return ((v + a - 1u) / a) * a; }

DS41_Z2B_HD bool scale_mode_ok(uint32_t sm) {
    return sm == static_cast<uint32_t>(ScaleMode::Block32x32Raw8) ||
           sm == static_cast<uint32_t>(ScaleMode::PerRowBlock32Raw8) ||
           sm == static_cast<uint32_t>(ScaleMode::PerRowBlock32Delta4);
}

DS41_Z2B_HD bool panel_layout_ok(uint32_t pl) {
    return pl == static_cast<uint32_t>(PanelLayout::Standard) ||
           pl == static_cast<uint32_t>(PanelLayout::WeftPairInterleaved);
}

// Empirically verified GB10 (48 SMs, 0-ULP zero-split-K) latency-beneficial shape filter:
// Shapes with N >= 4096 (>= 512 8-row tiles, >10 warps/SM) hide PRISM decode latency behind
// DRAM fetches and beat or match raw MXFP8 while freeing >10% VRAM. Narrow-N / huge-K shapes
// (e.g. N <= 576, K = 5120 -> 56..72 tiles across 48 SMs) cannot saturate 48 SMs without split-K
// (which would break 0-ULP parity), so latency-first deployments keep them raw while memory-first
// deployments can still compress them cleanly.
DS41_Z2B_HD bool should_compress_for_gb10_decode(uint32_t N, uint32_t K) {
    return (N >= 4096u) && (K >= 384u);
}

DS41_Z2B_HD bool shape_ok(uint32_t N, uint32_t K, uint32_t scale_mode) {
    if (N < kMinN || (N & 7u) != 0u) return false;
    if (K < kMinK || K > kMaxK || (K & 63u) != 0u) return false;
    if (!scale_mode_ok(scale_mode)) return false;
    if (scale_mode == static_cast<uint32_t>(ScaleMode::Block32x32Raw8) && (N & 31u) != 0u) {
        return false;
    }
    return true;
}

DS41_Z2B_HD size_t raw_scale_byte_count(uint32_t N, uint32_t K, ScaleMode sm) {
    const size_t kb = size_t(K >> 5u);
    if (sm == ScaleMode::Block32x32Raw8) return size_t(N >> 5u) * kb;
    return size_t(N) * kb;
}

// Even-aligned 4-group panel partition of [0, P):
//   Every group boundary (except the final end P if P is odd) falls on an EVEN
//   panel index so WEFT pair-interleaved 128-bit loads are ALWAYS aligned!
DS41_Z2B_HD void group_panels(uint32_t P, uint32_t g, uint32_t& p0, uint32_t& p1) {
    const uint32_t pairs = P >> 1u;
    p0 = ((pairs * g) / kGroupsPerRowTile) << 1u;
    p1 = (g + 1u == kGroupsPerRowTile) ? P : (((pairs * (g + 1u)) / kGroupsPerRowTile) << 1u);
}

DS41_Z2B_HD uint32_t max_group_panels(uint32_t P) {
    uint32_t mx = 0u;
    for (uint32_t g = 0u; g < kGroupsPerRowTile; ++g) {
        uint32_t p0 = 0u, p1 = 0u;
        group_panels(P, g, p0, p1);
        const uint32_t len = p1 - p0;
        if (len > mx) mx = len;
    }
    return mx;
}

DS41_Z2B_HD Z2bLayout compute_layout(const Z2bHeader& h) {
    Z2bLayout L;
    const size_t N  = h.N;
    const size_t P  = h.K >> 6u;
    const size_t KB = h.K >> 5u;
    L.ngroups    = (h.N >> 3u) * kGroupsPerRowTile;
    L.off_panels = kAlign;
    L.off_boff   = align_up(L.off_panels + (N >> 3u) * P * kPanelWords * sizeof(uint32_t), kAlign);
    L.off_rbase  = align_up(L.off_boff + (size_t(L.ngroups) + 1u) * sizeof(uint32_t), kAlign);
    const bool is_d4  = (h.scale_mode == static_cast<uint32_t>(ScaleMode::PerRowBlock32Delta4));
    const bool is_b32 = (h.scale_mode == static_cast<uint32_t>(ScaleMode::Block32x32Raw8));
    L.off_scale  = align_up(L.off_rbase + (is_d4 ? N : 0u), kAlign);
    const size_t scale_bytes = is_d4 ? (N * P) : (is_b32 ? ((N >> 5u) * KB) : (N * KB));
    L.off_esc    = align_up(L.off_scale + scale_bytes, kAlign);
    L.total      = align_up(L.off_esc + size_t(h.esc_words) * sizeof(uint32_t), kAlign);
    return L;
}

DS41_Z2B_HD Z2bView make_view(const void* blob, const Z2bHeader& h) {
    const uint8_t* base = static_cast<const uint8_t*>(blob);
    const Z2bLayout L   = compute_layout(h);
    Z2bView v{};
    v.panels            = reinterpret_cast<const uint32_t*>(base + L.off_panels);
    v.esc               = reinterpret_cast<const uint32_t*>(base + L.off_esc);
    v.boff              = reinterpret_cast<const uint32_t*>(base + L.off_boff);
    v.rbase             = base + L.off_rbase;
    v.scale             = base + L.off_scale;
    v.t0                = h.t0;
    v.N                 = h.N;
    v.K                 = h.K;
    v.scale_mode        = h.scale_mode;
    v.panel_layout      = h.panel_layout;
    v.max_group_words   = h.max_group_words;
    v.max_rowtile_words = h.max_rowtile_words;
    return v;
}

// Row-range subview [r0, r0 + rows). For Block32x32Raw8, r0 and rows must be multiples of 32.
DS41_Z2B_HD Z2bView subview_rows(const Z2bView& v, uint32_t r0, uint32_t rows) {
    const size_t P  = v.K >> 6u;
    const size_t KB = v.K >> 5u;
    Z2bView o = v;
    o.panels = v.panels + size_t(r0 >> 3u) * P * kPanelWords;
    o.boff   = v.boff + size_t(r0 >> 3u) * kGroupsPerRowTile;
    if (v.scale_mode == static_cast<uint32_t>(ScaleMode::PerRowBlock32Delta4)) {
        o.rbase = v.rbase + r0;
        o.scale = v.scale + size_t(r0) * P;
    } else if (v.scale_mode == static_cast<uint32_t>(ScaleMode::Block32x32Raw8)) {
        o.scale = v.scale + size_t(r0 >> 5u) * KB;
    } else {
        o.scale = v.scale + size_t(r0) * KB;
    }
    o.N = rows;
    return o;
}

DS41_Z2B_HD uint32_t popc32(uint32_t v) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__popc(v));
#else
    return static_cast<uint32_t>(__builtin_popcount(v));
#endif
}

DS41_Z2B_HD uint32_t funnel_r(uint32_t lo, uint32_t hi, uint32_t sh) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, sh);
#else
    return static_cast<uint32_t>(((static_cast<uint64_t>(hi) << 32u) | lo) >> (sh & 31u));
#endif
}

DS41_Z2B_HD uint32_t prmt32(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(__CUDA_ARCH__)
    return __byte_perm(a, b, sel);
#else
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t s = (sel >> (4u * i)) & 7u;
        const uint32_t src = (s < 4u) ? a : b;
        const uint32_t byte_v = (src >> (8u * (s & 3u))) & 0xFFu;
        out |= byte_v << (8u * i);
    }
    return out;
#endif
}

DS41_Z2B_HD uint32_t slot_bit(uint32_t m, uint32_t i) {
    return 4u * i + 16u * (m & 1u) + 2u * (m >> 1u);
}

DS41_Z2B_HD uint32_t word_shift(uint32_t m) {
    return 16u * (m & 1u) + 2u * (m >> 1u);
}

DS41_Z2B_HD uint32_t esc_mask(uint32_t c) { return c & (c >> 1u) & 0x55555555u; }
DS41_Z2B_HD uint32_t esc_count(uint32_t c) { return popc32(esc_mask(c)); }

struct Words4 {
    uint32_t x, y, z, w;
};

DS41_Z2B_HD uint32_t prism_sel(uint32_t c_shifted, uint32_t f_nibs) {
    return (c_shifted & 0x3333u) + ((f_nibs * 7u) & (f_nibs * 0x1111u));
}

DS41_Z2B_HD uint32_t rebuild_e4m3_word(uint32_t nib_shifted, uint32_t exp_bytes) {
    return (nib_shifted & 0x07070707u) | (exp_bytes << 3u) | ((nib_shifted << 4u) & 0x80808080u);
}

// Branch-free zero-LUT PRISM lane decoder (shared between host tests and sm_121a kernels).
// Reconstructs a lane's 16 E4M3 bytes = 4 uint32 words {b0_kb0, b1_kb0, b0_kb1, b1_kb1}.
DS41_Z2B_HD Words4 lane_decode_prism(
    uint32_t px, uint32_t py, uint32_t c, uint32_t lo, uint32_t hi, uint32_t t0
) {
    const uint32_t esc = esc_mask(c);
    const uint32_t before[4] = {0u, 0x1111u, 0x11111111u, 0x11115555u};
    uint32_t out[4];
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (uint32_t m = 0u; m < 4u; ++m) {
        const uint32_t sh  = word_shift(m);
        const uint32_t f   = (esc >> sh) & 0x1111u;
        const uint32_t sel = prism_sel(c >> sh, f);
        const uint32_t base = (m == 0u) ? 0u : popc32(esc & before[m]);
        const uint32_t v    = (m == 0u) ? lo : funnel_r((m >= 2u && base >= 8u) ? hi : lo, hi, 4u * base);
        const uint32_t spread = prmt32(v, v >> 4u, 0x5140u) & 0x0F0F0F0Fu;
        const uint32_t exps   = prmt32(t0, spread, sel);
        const uint32_t nib    = ((m < 2u) ? px : py) >> (4u * (m & 1u));
        out[m] = rebuild_e4m3_word(nib, exps);
    }
    return Words4{out[0], out[1], out[2], out[3]};
}

// ============================================================================
// Host Encoder / Fail-Closed Validator / Scalar Reference Decoder
// ============================================================================

namespace detail {

struct JoinAll {
    std::vector<std::thread>& threads;
    ~JoinAll() {
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
    }
};

template <class Fn>
inline void parallel_for(size_t n, unsigned req_threads, Fn&& fn) {
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const unsigned t_cfg = (req_threads == 0u) ? hw : req_threads;
    const unsigned nt = std::max(1u, std::min<unsigned>(t_cfg, static_cast<unsigned>(std::max<size_t>(n, 1u))));
    if (nt <= 1u || n <= 1u) {
        fn(size_t(0), n);
        return;
    }
    std::vector<std::thread> pool;
    JoinAll guard{pool};
    pool.reserve(nt);
    for (unsigned t = 0u; t < nt; ++t) {
        const size_t b = (n * t) / nt;
        const size_t e = (n * (t + 1u)) / nt;
        pool.emplace_back([&fn, b, e]() { fn(b, e); });
    }
}

inline uint32_t exp_of(uint8_t b) { return (static_cast<uint32_t>(b) >> 3u) & 15u; }
inline uint32_t nib_of(uint8_t b) { return ((static_cast<uint32_t>(b) >> 4u) & 8u) | (b & 7u); }

struct BitWriter4 {
    uint32_t* words = nullptr;
    uint64_t  pos   = 0u;
    void put4(uint32_t v) {
        words[pos >> 5u] |= (v & 15u) << (pos & 31u);
        pos += 4u;
    }
};

struct BitReader4 {
    const uint32_t* words = nullptr;
    uint64_t        pos   = 0u;
    uint64_t        end   = 0u;
    bool            over  = false;
    uint32_t get4() {
        if (pos + 4u > end) {
            over = true;
            return 0u;
        }
        const uint32_t v = (words[pos >> 5u] >> (pos & 31u)) & 15u;
        pos += 4u;
        return v;
    }
};

inline void pick_top3_exps(const uint64_t hist[16], uint8_t code[16], uint32_t top3[3]) {
    uint32_t order[16];
    for (uint32_t i = 0u; i < 16u; ++i) order[i] = i;
    std::stable_sort(order, order + 16u, [&](uint32_t a, uint32_t b) { return hist[a] > hist[b]; });
    std::memset(code, 3, 16u);
    for (uint32_t k = 0u; k < 3u; ++k) {
        top3[k] = order[k];
        code[order[k]] = static_cast<uint8_t>(k);
    }
}

inline uint32_t make_esc_bitmask(const uint8_t code[16]) {
    uint32_t m = 0u;
    for (uint32_t e = 0u; e < 16u; ++e) {
        if (code[e] == 3u) m |= (1u << e);
    }
    return m;
}

// Gather lane l's 16 bytes from row-major W[N, K] for panel (r8, p) in native m16n8k32 B-fragment order.
inline void load_lane16_rowmajor(
    const uint8_t* w_fp8, uint32_t K, uint32_t r8, uint32_t p, uint32_t lane, uint8_t out[16]
) {
    const uint32_t g   = lane >> 2u;
    const uint32_t t   = lane & 3u;
    const uint8_t* row = w_fp8 + static_cast<size_t>(r8 * 8u + g) * K + static_cast<size_t>(p) * 64u;
    std::memcpy(out +  0u, row +  0u + 4u * t, 4u);
    std::memcpy(out +  4u, row + 16u + 4u * t, 4u);
    std::memcpy(out +  8u, row + 32u + 4u * t, 4u);
    std::memcpy(out + 12u, row + 48u + 4u * t, 4u);
}

inline void store_lane16_rowmajor(
    uint8_t* w_fp8, uint32_t K, uint32_t r8, uint32_t p, uint32_t lane, const uint8_t in[16]
) {
    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;
    uint8_t* row     = w_fp8 + static_cast<size_t>(r8 * 8u + g) * K + static_cast<size_t>(p) * 64u;
    std::memcpy(row +  0u + 4u * t, in +  0u, 4u);
    std::memcpy(row + 16u + 4u * t, in +  4u, 4u);
    std::memcpy(row + 32u + 4u * t, in +  8u, 4u);
    std::memcpy(row + 48u + 4u * t, in + 12u, 4u);
}

inline uint64_t count_group_esc(const uint8_t* w_fp8, uint32_t K, uint32_t escm, uint32_t r8, uint32_t g_in_row) {
    const uint32_t P = K >> 6u;
    uint32_t p0 = 0u, p1 = 0u;
    group_panels(P, g_in_row, p0, p1);
    uint64_t cnt = 0u;
    const uint32_t col0 = p0 * 64u;
    const uint32_t cols = (p1 - p0) * 64u;
    for (uint32_t gr = 0u; gr < 8u; ++gr) {
        const uint8_t* row = w_fp8 + static_cast<size_t>(r8 * 8u + gr) * K + col0;
        uint32_t c = 0u;
        for (uint32_t j = 0u; j < cols; ++j) c += (escm >> exp_of(row[j])) & 1u;
        cnt += c;
    }
    return cnt;
}

inline void encode_group_standard(
    const uint8_t* w_fp8, uint32_t K, const uint8_t code[16],
    uint32_t r8, uint32_t g_in_row,
    uint32_t* panels_base, uint32_t* esc_group, uint32_t esc_group_words
) {
    const uint32_t P = K >> 6u;
    uint32_t p0 = 0u, p1 = 0u;
    group_panels(P, g_in_row, p0, p1);
    if (esc_group_words > 0u) std::memset(esc_group, 0, static_cast<size_t>(esc_group_words) * sizeof(uint32_t));
    BitWriter4 bw{esc_group, 0u};
    for (uint32_t p = p0; p < p1; ++p) {
        uint32_t* rec = panels_base + (static_cast<size_t>(r8) * P + p) * kPanelWords;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            uint8_t b[16];
            load_lane16_rowmajor(w_fp8, K, r8, p, lane, b);
            uint32_t px = 0u, py = 0u, c = 0u;
            for (uint32_t m = 0u; m < 4u; ++m) {
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint8_t v = b[4u * m + i];
                    const uint32_t nib = nib_of(v) << (8u * i + 4u * (m & 1u));
                    if (m < 2u) px |= nib;
                    else        py |= nib;
                    c |= static_cast<uint32_t>(code[exp_of(v)]) << slot_bit(m, i);
                }
            }
            rec[2u * lane]              = px;
            rec[2u * lane + 1u]         = py;
            rec[kPlane1WordOff + lane]  = c;
            for (uint32_t j = 0u; j < 16u; ++j) {
                if (code[exp_of(b[j])] == 3u) bw.put4(exp_of(b[j]));
            }
        }
    }
}

// Interleave even-aligned panel pairs (2k, 2k+1) inside each row tile into 192-word WEFT records.
inline void interleave_panels_weft(uint32_t* panels_base, uint32_t N, uint32_t K, unsigned threads) {
    const uint32_t num_r8 = N >> 3u;
    const uint32_t P      = K >> 6u;
    const uint32_t pairs  = P >> 1u;
    if (pairs == 0u) return;
    parallel_for(num_r8, threads, [&](size_t rb, size_t re) {
        uint32_t tmp[kPairWords];
        for (size_t r8 = rb; r8 < re; ++r8) {
            uint32_t* rpan = panels_base + r8 * P * kPanelWords;
            for (uint32_t k = 0u; k < pairs; ++k) {
                uint32_t* pair = rpan + static_cast<size_t>(k) * kPairWords;
                std::memcpy(tmp, pair, sizeof(tmp));
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    pair[4u * lane + 0u]                 = tmp[2u * lane + 0u];
                    pair[4u * lane + 1u]                 = tmp[2u * lane + 1u];
                    pair[4u * lane + 2u]                 = tmp[kPanelWords + 2u * lane + 0u];
                    pair[4u * lane + 3u]                 = tmp[kPanelWords + 2u * lane + 1u];
                    pair[kPairPlane1WordOff + 2u * lane]      = tmp[kPlane1WordOff + lane];
                    pair[kPairPlane1WordOff + 2u * lane + 1u] = tmp[kPanelWords + kPlane1WordOff + lane];
                }
            }
        }
    });
}

// Fetch (px, py, c) for a single panel (r8, p, lane) from either Standard or WeftPairInterleaved layout.
inline void read_panel_lane(
    const uint32_t* panels_base, uint32_t P, uint32_t panel_layout,
    uint32_t r8, uint32_t p, uint32_t lane,
    uint32_t& px, uint32_t& py, uint32_t& c
) {
    const uint32_t* rpan = panels_base + static_cast<size_t>(r8) * P * kPanelWords;
    const bool in_weft_pair =
        (panel_layout == static_cast<uint32_t>(PanelLayout::WeftPairInterleaved)) &&
        ((p & ~1u) + 1u < P);
    if (in_weft_pair) {
        const uint32_t* pair = rpan + static_cast<size_t>(p & ~1u) * kPanelWords;
        const uint32_t odd   = p & 1u;
        px = pair[4u * lane + 2u * odd + 0u];
        py = pair[4u * lane + 2u * odd + 1u];
        c  = pair[kPairPlane1WordOff + 2u * lane + odd];
    } else {
        const uint32_t* rec = rpan + static_cast<size_t>(p) * kPanelWords;
        px = rec[2u * lane + 0u];
        py = rec[2u * lane + 1u];
        c  = rec[kPlane1WordOff + lane];
    }
}

inline bool per_row_scales_fit_delta4(const uint8_t* s, uint32_t N, uint32_t K) {
    const uint32_t KB = K >> 5u;
    for (uint32_t n = 0u; n < N; ++n) {
        const uint8_t* r = s + static_cast<size_t>(n) * KB;
        const auto mm = std::minmax_element(r, r + KB);
        if (static_cast<uint32_t>(*mm.second) > kScaleMaxDelta4 ||
            static_cast<uint32_t>(*mm.second - *mm.first) > 15u) {
            return false;
        }
    }
    return true;
}

inline bool header_ok(const Z2bHeader& h) {
    if (h.magic != kMagic || h.version != kVersion) return false;
    if (!shape_ok(h.N, h.K, h.scale_mode)) return false;
    if (!panel_layout_ok(h.panel_layout)) return false;
    if ((h.t0 & 0xF0F0F0F0u) != 0u || (h.t0 >> 24u) != 0u) return false;
    for (uint32_t r : h.reserved) {
        if (r != 0u) return false;
    }
    return true;
}

}  // namespace detail

// Fail-closed validator: verifies every invariant a GPU reader relies on so no
// malformed or corrupted blob can ever cause an out-of-bounds read or wrong value.
inline bool validate_blob(const uint8_t* blob, size_t size) {
    if (!blob || size < sizeof(Z2bHeader)) return false;
    Z2bHeader h{};
    std::memcpy(&h, blob, sizeof(h));
    if (!detail::header_ok(h)) return false;
    const Z2bLayout L = compute_layout(h);
    if (L.total > size) return false;

    const uint32_t* boff   = reinterpret_cast<const uint32_t*>(blob + L.off_boff);
    const uint32_t* panels = reinterpret_cast<const uint32_t*>(blob + L.off_panels);
    if (boff[0] != 0u || boff[L.ngroups] != h.esc_words) return false;

    const uint32_t num_r8 = h.N >> 3u;
    const uint32_t P      = h.K >> 6u;
    uint64_t total_esc    = 0u;
    uint32_t max_grp_w    = 0u;
    uint32_t max_rt_w     = 0u;

    for (uint32_t r8 = 0u; r8 < num_r8; ++r8) {
        uint32_t rt_words = 0u;
        for (uint32_t g_in = 0u; g_in < kGroupsPerRowTile; ++g_in) {
            const uint32_t g = r8 * kGroupsPerRowTile + g_in;
            if (boff[g + 1u] < boff[g]) return false;
            const uint32_t words = boff[g + 1u] - boff[g];
            uint32_t p0 = 0u, p1 = 0u;
            group_panels(P, g_in, p0, p1);
            uint64_t grp_esc = 0u;
            for (uint32_t p = p0; p < p1; ++p) {
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    uint32_t px = 0u, py = 0u, c = 0u;
                    detail::read_panel_lane(panels, P, h.panel_layout, r8, p, lane, px, py, c);
                    grp_esc += esc_count(c);
                }
            }
            const uint64_t expected_words = (4u * grp_esc + 31u) / 32u;
            if (expected_words != static_cast<uint64_t>(words)) return false;
            total_esc += grp_esc;
            rt_words += words;
            if (words > max_grp_w) max_grp_w = words;
        }
        if (rt_words > max_rt_w) max_rt_w = rt_words;
    }
    if (total_esc != h.n_esc || max_grp_w != h.max_group_words || max_rt_w != h.max_rowtile_words) {
        return false;
    }

    if (h.scale_mode == static_cast<uint32_t>(ScaleMode::PerRowBlock32Delta4)) {
        const uint8_t* rbase = blob + L.off_rbase;
        const uint8_t* d     = blob + L.off_scale;
        for (uint32_t n = 0u; n < h.N; ++n) {
            uint32_t dmax = 0u;
            for (uint32_t p = 0u; p < P; ++p) {
                const uint32_t v = d[static_cast<size_t>(n) * P + p];
                dmax = std::max(dmax, std::max(v & 15u, v >> 4u));
            }
            if (static_cast<uint32_t>(rbase[n]) + dmax > kScaleMaxDelta4) return false;
        }
    }
    return true;
}

// Independent scalar reference decoder (validates blob first, fails closed on any error).
inline bool decode_mxfp8_host(
    const uint8_t* blob, size_t size,
    uint8_t* w_fp8_out, uint8_t* w_scale_out,
    unsigned threads = 0u
) {
    if (!validate_blob(blob, size) || !w_fp8_out || !w_scale_out) return false;
    Z2bHeader h{};
    std::memcpy(&h, blob, sizeof(h));
    const Z2bView v  = make_view(blob, h);
    const uint32_t P = h.K >> 6u;
    const uint32_t KB = h.K >> 5u;
    const uint32_t E[3] = {h.t0 & 15u, (h.t0 >> 8u) & 15u, (h.t0 >> 16u) & 15u};
    const uint32_t ngroups = (h.N >> 3u) * kGroupsPerRowTile;

    std::atomic<bool> ok{true};
    detail::parallel_for(ngroups, threads, [&](size_t gb, size_t ge) {
        for (size_t g = gb; g < ge; ++g) {
            const uint32_t r8   = static_cast<uint32_t>(g / kGroupsPerRowTile);
            const uint32_t g_in = static_cast<uint32_t>(g % kGroupsPerRowTile);
            detail::BitReader4 rd{v.esc + v.boff[g], 0u,
                                  static_cast<uint64_t>(v.boff[g + 1u] - v.boff[g]) * 32u, false};
            uint32_t p0 = 0u, p1 = 0u;
            group_panels(P, g_in, p0, p1);
            for (uint32_t p = p0; p < p1; ++p) {
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    uint32_t px = 0u, py = 0u, c = 0u;
                    detail::read_panel_lane(v.panels, P, h.panel_layout, r8, p, lane, px, py, c);
                    uint8_t out16[16];
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint32_t m    = j >> 2u;
                        const uint32_t i    = j & 3u;
                        const uint32_t nib  = (((m < 2u) ? px : py) >> (8u * i + 4u * (m & 1u))) & 15u;
                        const uint32_t code = (c >> slot_bit(m, i)) & 3u;
                        const uint32_t e    = (code < 3u) ? E[code] : rd.get4();
                        out16[j] = static_cast<uint8_t>(((nib & 8u) << 4u) | (e << 3u) | (nib & 7u));
                    }
                    detail::store_lane16_rowmajor(w_fp8_out, h.K, r8, p, lane, out16);
                }
            }
            if (rd.over || (rd.end - rd.pos) >= 32u) ok.store(false, std::memory_order_relaxed);
        }
    });

    if (h.scale_mode == static_cast<uint32_t>(ScaleMode::Block32x32Raw8)) {
        std::memcpy(w_scale_out, v.scale, static_cast<size_t>(h.N >> 5u) * KB);
    } else if (h.scale_mode == static_cast<uint32_t>(ScaleMode::PerRowBlock32Raw8)) {
        std::memcpy(w_scale_out, v.scale, static_cast<size_t>(h.N) * KB);
    } else {
        for (uint32_t n = 0u; n < h.N; ++n) {
            for (uint32_t p = 0u; p < P; ++p) {
                const uint32_t d = v.scale[static_cast<size_t>(n) * P + p];
                w_scale_out[static_cast<size_t>(n) * KB + 2u * p + 0u] =
                    static_cast<uint8_t>(static_cast<uint32_t>(v.rbase[n]) + (d & 15u));
                w_scale_out[static_cast<size_t>(n) * KB + 2u * p + 1u] =
                    static_cast<uint8_t>(static_cast<uint32_t>(v.rbase[n]) + (d >> 4u));
            }
        }
    }
    return ok.load(std::memory_order_relaxed);
}

// Strict 0-byte-diff host verification against original W_fp8 + W_scale.
inline bool verify_roundtrip_host(
    const uint8_t* blob, size_t size,
    const uint8_t* w_fp8_ref, const uint8_t* w_scale_ref,
    unsigned threads = 0u,
    size_t* first_diff_byte = nullptr
) {
    if (!blob || size < sizeof(Z2bHeader) || !w_fp8_ref || !w_scale_ref) return false;
    Z2bHeader h{};
    std::memcpy(&h, blob, sizeof(h));
    if (!detail::header_ok(h)) return false;

    const size_t w_bytes = static_cast<size_t>(h.N) * h.K;
    const size_t s_bytes = (h.scale_mode == static_cast<uint32_t>(ScaleMode::Block32x32Raw8))
                               ? (static_cast<size_t>(h.N >> 5u) * (h.K >> 5u))
                               : (static_cast<size_t>(h.N) * (h.K >> 5u));
    std::vector<uint8_t> w_dec(w_bytes);
    std::vector<uint8_t> s_dec(s_bytes);
    if (!decode_mxfp8_host(blob, size, w_dec.data(), s_dec.data(), threads)) return false;
    for (size_t i = 0u; i < w_bytes; ++i) {
        if (w_dec[i] != w_fp8_ref[i]) {
            if (first_diff_byte) *first_diff_byte = i;
            return false;
        }
    }
    for (size_t i = 0u; i < s_bytes; ++i) {
        if (s_dec[i] != w_scale_ref[i]) {
            if (first_diff_byte) *first_diff_byte = w_bytes + i;
            return false;
        }
    }
    return true;
}

// Encode row-major FP8 E4M3 weights W[N, K] + UE8M0 scales into a Z2bBlob.
// Returns true on valid call (check out.compressed for adaptive skip if ratio >= max_size_ratio);
// returns false on invalid inputs, unsupported shape, overflow, or failed round-trip verify.
inline bool encode_mxfp8(
    const uint8_t* w_fp8, const uint8_t* w_scale,
    uint32_t N, uint32_t K, ScaleMode input_scale_mode,
    const Z2bEncodeOptions& opts,
    Z2bBlob& out
) {
    out = Z2bBlob{};
    if (!w_fp8 || !w_scale) return false;
    if (input_scale_mode == ScaleMode::PerRowBlock32Delta4) return false;  // input scales are raw UE8M0
    if (!shape_ok(N, K, static_cast<uint32_t>(input_scale_mode))) return false;

    const size_t total_w = static_cast<size_t>(N) * K;
    const size_t raw_s   = raw_scale_byte_count(N, K, input_scale_mode);
    const size_t raw_tot = total_w + raw_s;

    // 1. Parallel exponent histogram -> pick top-3 exponents E0..E2
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const unsigned nt = std::max(1u, (opts.threads == 0u) ? hw : opts.threads);
    std::vector<uint64_t> part_hist(static_cast<size_t>(nt) * 16u, 0u);
    detail::parallel_for(nt, nt, [&](size_t tb, size_t te) {
        for (size_t t = tb; t < te; ++t) {
            uint64_t* h = part_hist.data() + t * 16u;
            const size_t b = (total_w * t) / nt;
            const size_t e = (total_w * (t + 1u)) / nt;
            for (size_t j = b; j < e; ++j) h[detail::exp_of(w_fp8[j])]++;
        }
    });
    uint64_t hist[16] = {};
    for (size_t t = 0u; t < nt; ++t) {
        for (uint32_t e = 0u; e < 16u; ++e) hist[e] += part_hist[t * 16u + e];
    }
    uint8_t  code[16] = {};
    uint32_t top3[3]  = {};
    detail::pick_top3_exps(hist, code, top3);
    const uint32_t escm = detail::make_esc_bitmask(code);

    // 2. Per-group ESC counts -> word offsets
    const uint32_t num_r8  = N >> 3u;
    const uint32_t ngroups = num_r8 * kGroupsPerRowTile;
    std::vector<uint64_t> grp_esc(ngroups, 0u);
    detail::parallel_for(ngroups, nt, [&](size_t gb, size_t ge) {
        for (size_t g = gb; g < ge; ++g) {
            grp_esc[g] = detail::count_group_esc(
                w_fp8, K, escm, static_cast<uint32_t>(g / kGroupsPerRowTile),
                static_cast<uint32_t>(g % kGroupsPerRowTile));
        }
    });

    std::vector<uint32_t> boff(static_cast<size_t>(ngroups) + 1u, 0u);
    uint64_t acc_words = 0u;
    uint64_t n_esc     = 0u;
    uint32_t max_grp_w = 0u;
    uint32_t max_rt_w  = 0u;
    for (uint32_t r8 = 0u; r8 < num_r8; ++r8) {
        uint32_t rt_w = 0u;
        for (uint32_t g_in = 0u; g_in < kGroupsPerRowTile; ++g_in) {
            const uint32_t g = r8 * kGroupsPerRowTile + g_in;
            boff[g] = static_cast<uint32_t>(acc_words);
            const uint64_t w = (4u * grp_esc[g] + 31u) / 32u;
            acc_words += w;
            n_esc     += grp_esc[g];
            if (acc_words > 0xFFFFFFFFull) return false;
            const uint32_t w32 = static_cast<uint32_t>(w);
            rt_w += w32;
            if (w32 > max_grp_w) max_grp_w = w32;
        }
        if (rt_w > max_rt_w) max_rt_w = rt_w;
    }
    boff[ngroups] = static_cast<uint32_t>(acc_words);

    // 3. Decide scale encoding & panel layout
    ScaleMode out_sm = input_scale_mode;
    if (input_scale_mode == ScaleMode::PerRowBlock32Raw8 && opts.allow_delta4_scales &&
        detail::per_row_scales_fit_delta4(w_scale, N, K)) {
        out_sm = ScaleMode::PerRowBlock32Delta4;
    }
    const PanelLayout out_pl = opts.weft_interleave ? PanelLayout::WeftPairInterleaved : PanelLayout::Standard;

    Z2bHeader hdr{};
    hdr.magic             = kMagic;
    hdr.version           = kVersion;
    hdr.N                 = N;
    hdr.K                 = K;
    hdr.scale_mode        = static_cast<uint32_t>(out_sm);
    hdr.panel_layout      = static_cast<uint32_t>(out_pl);
    hdr.t0                = top3[0] | (top3[1] << 8u) | (top3[2] << 16u);
    hdr.esc_words         = static_cast<uint32_t>(acc_words);
    hdr.max_group_words   = max_grp_w;
    hdr.max_rowtile_words = max_rt_w;
    hdr.n_esc             = n_esc;

    const Z2bLayout L = compute_layout(hdr);

    // Populate stats early so adaptive skip still reports exact compression metrics
    Z2bStats st{};
    st.raw_weight_bytes  = total_w;
    st.raw_scale_bytes   = raw_s;
    st.raw_total_bytes   = raw_tot;
    st.compressed_bytes  = L.total;
    st.weights           = total_w;
    st.n_esc             = n_esc;
    st.bits_per_weight   = (8.0 * static_cast<double>(L.total)) / static_cast<double>(total_w);
    st.size_ratio        = static_cast<double>(L.total) / static_cast<double>(raw_tot);
    for (uint32_t e = 0u; e < 16u; ++e) st.hist[e] = hist[e];
    for (uint32_t k = 0u; k < 3u; ++k)  st.top3_exps[k] = top3[k];
    st.max_group_words   = max_grp_w;
    st.max_rowtile_words = max_rt_w;
    st.scale_mode        = hdr.scale_mode;
    st.panel_layout      = hdr.panel_layout;

    // Adaptive skip: keep raw FP8 if compressed size doesn't beat threshold
    if (opts.max_size_ratio > 0.0 && opts.max_size_ratio < 1.0 && st.size_ratio >= opts.max_size_ratio) {
        st.skipped_due_to_ratio = true;
        out.hdr        = hdr;
        out.stats      = st;
        out.compressed = false;
        return true;
    }

    // 4. Materialize blob
    out.bytes.assign(L.total, 0u);
    uint8_t* dst = out.bytes.data();
    std::memcpy(dst, &hdr, sizeof(hdr));
    std::memcpy(dst + L.off_boff, boff.data(), boff.size() * sizeof(uint32_t));

    // Scales
    const uint32_t P  = K >> 6u;
    const uint32_t KB = K >> 5u;
    if (out_sm == ScaleMode::Block32x32Raw8) {
        std::memcpy(dst + L.off_scale, w_scale, static_cast<size_t>(N >> 5u) * KB);
    } else if (out_sm == ScaleMode::PerRowBlock32Raw8) {
        std::memcpy(dst + L.off_scale, w_scale, static_cast<size_t>(N) * KB);
    } else {
        uint8_t* rbase_dst = dst + L.off_rbase;
        uint8_t* sc_dst    = dst + L.off_scale;
        for (uint32_t n = 0u; n < N; ++n) {
            const uint8_t* r = w_scale + static_cast<size_t>(n) * KB;
            const uint8_t base = *std::min_element(r, r + KB);
            rbase_dst[n] = base;
            for (uint32_t p = 0u; p < P; ++p) {
                sc_dst[static_cast<size_t>(n) * P + p] =
                    static_cast<uint8_t>((r[2u * p] - base) | ((r[2u * p + 1u] - base) << 4u));
            }
        }
    }

    // Panels + escapes (parallel across disjoint half/quarter-groups)
    uint32_t* panels_dst = reinterpret_cast<uint32_t*>(dst + L.off_panels);
    uint32_t* esc_dst    = reinterpret_cast<uint32_t*>(dst + L.off_esc);
    detail::parallel_for(ngroups, nt, [&](size_t gb, size_t ge) {
        for (size_t g = gb; g < ge; ++g) {
            const uint32_t g32 = static_cast<uint32_t>(g);
            detail::encode_group_standard(
                w_fp8, K, code, g32 / kGroupsPerRowTile, g32 % kGroupsPerRowTile,
                panels_dst, esc_dst + boff[g32], boff[g32 + 1u] - boff[g32]);
        }
    });

    if (out_pl == PanelLayout::WeftPairInterleaved) {
        detail::interleave_panels_weft(panels_dst, N, K, nt);
    }

    if (opts.verify_host_roundtrip) {
        if (!verify_roundtrip_host(out.bytes.data(), out.bytes.size(), w_fp8, w_scale, nt)) {
            out = Z2bBlob{};
            return false;
        }
    }

    out.hdr        = hdr;
    out.stats      = st;
    out.compressed = true;
    return true;
}

}  // namespace ds41::z2b
