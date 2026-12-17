#pragma once
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#if defined(__aarch64__) && !defined(__CUDACC__)
#include <arm_neon.h>
#endif

namespace ds41::comm {

// ============================================================================
// Dual-Rail 200G ConnectX-7 RoCE Direct-4 Transport (libibverbs)
//
// Keeps small M <= 8 decode payloads (<= kSingleRailThresholdBytes = 16 KiB)
// on a single rail (Rail 0) to avoid dual-rail doorbell/CQ overhead, and
// automatically stripes payloads > 16 KiB across BOTH 200G rails:
//   Rail 0: rocep1s0f0   (GID 3, 198.51.100.11..14) -> [0 .. len/2)
//   Rail 1: roceP2p1s0f0 (GID 3, 192.0.2.1..4) -> [len/2 .. len)
// Uses one-shot RDMA_WRITE_WITH_IMM (MTU 1024 safe for CRS812 MTU 1500).
// ============================================================================

inline constexpr size_t kSingleRailThresholdBytes = 16384;
inline constexpr uint8_t kDefaultRoceQpTimeout    = 10; // 4.096 us * 2^10 = 4.19 ms (was 14 = 67.1 ms)
inline constexpr uint8_t kDefaultRoceTrafficClass = 0;  // 0 = default (non-PFC); 106 = DSCP 26 / ECN / TC3

// Parses a RoCEv2 GRH traffic_class integer in [0..255].
// Empty/null returns kDefaultRoceTrafficClass (0). Out-of-range integers clamp to [0, 255]
// and non-integer strings fall back to 0, emitting a concise stderr warning when requested.
inline uint8_t parse_rdma_traffic_class(
    const char* raw,
    const char* env_name = "DS41_RDMA_TRAFFIC_CLASS",
    bool warn_on_invalid = true,
    bool* valid_out = nullptr
) noexcept {
    if (raw == nullptr || raw[0] == '\0') {
        if (valid_out) *valid_out = true;
        return kDefaultRoceTrafficClass;
    }
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0') {
        if (valid_out) *valid_out = false;
        if (warn_on_invalid) {
            std::fprintf(stderr,
                "[ds41_rdma] WARNING: invalid %s='%s' (expected integer 0..255); using default %u\n",
                env_name ? env_name : "DS41_RDMA_TRAFFIC_CLASS",
                raw,
                static_cast<unsigned>(kDefaultRoceTrafficClass));
        }
        return kDefaultRoceTrafficClass;
    }
    if (errno == ERANGE || parsed < 0L || parsed > 255L) {
        const uint8_t clamped = (parsed < 0L) ? 0u : 255u;
        if (valid_out) *valid_out = false;
        if (warn_on_invalid) {
            std::fprintf(stderr,
                "[ds41_rdma] WARNING: %s='%s' out of range [0..255]; clamping to %u\n",
                env_name ? env_name : "DS41_RDMA_TRAFFIC_CLASS",
                raw,
                static_cast<unsigned>(clamped));
        }
        return clamped;
    }
    if (valid_out) *valid_out = true;
    return static_cast<uint8_t>(parsed);
}

inline uint8_t resolve_rdma_traffic_class_env(bool warn_on_invalid = true) noexcept {
    return parse_rdma_traffic_class(
        std::getenv("DS41_RDMA_TRAFFIC_CLASS"),
        "DS41_RDMA_TRAFFIC_CLASS",
        warn_on_invalid);
}

// Direct-MR slab registration info exchanged over TCP control sockets for zero-copy
// one-sided RDMA_WRITE + inline completion flag ring transport.
struct DirectSlabMrInfo {
    uint64_t vaddr           = 0;
    uint64_t slab_bytes      = 0;
    uint32_t rkey0           = 0;
    uint32_t rkey1           = 0;
    uint64_t layout_checksum = 0;
};
static_assert(sizeof(DirectSlabMrInfo) == 32, "DirectSlabMrInfo must be 32 bytes");

struct DualRailConfig {
    std::string rail0_dev        = "rocep1s0f0";
    std::string rail1_dev        = "roceP2p1s0f0";
    int         gid_idx          = 3;
    std::string peer_ip          = "198.51.100.12";
    int         tcp_port         = 29610;
    bool        is_server        = false;
    size_t      buf_bytes        = 2 * 1024 * 1024;
    size_t      stripe_threshold = kSingleRailThresholdBytes; // <= 16 KiB single-rail; > 16 KiB dual-rail

    // Optional custom allocator/deallocator for TX/RX MR buffers (e.g. cudaHostAlloc(..., cudaHostAllocMapped)
    // and cudaFreeHost) so GPU kernels/DMA can access RDMA MRs directly without linking libcudart here.
    // If MR registration fails on custom memory, connect() falls back cleanly to posix_memalign.
    void* (*alloc_fn)(size_t bytes) = nullptr;
    void  (*free_fn)(void* ptr)     = nullptr;
    std::string local_ip; // TCP listener address. Standalone benchmarks may omit it.
};

// Per-hop rank skew diagnostics (populated ONLY when profile_skew_ is enabled; zero overhead when off).
struct HopSkewSample {
    double post_to_recv_us = 0.0; // local post -> peer RDMA_WRITE_WITH_IMM arrival (0 if already pending)
    double post_to_send_us = 0.0; // local post -> local RDMA_WRITE send completion
    bool   early_recv      = false; // peer arrived before we polled (local rank was slower)
    bool   valid           = false;
};

// ============================================================================
// Exact IEEE-754 FP32 <-> BF16 RNE & 0-ULP Canonical Reduction Primitives
//
// `float_to_bf16_rn` matches CUDA `__float2bfloat16_rn` bit-for-bit on ALL
// IEEE-754 inputs: normals, subnormals, +-0.0, +-inf, exact ties-to-even, and
// NaNs (canonical quiet NaN 0x7FFF).
// ============================================================================
inline uint16_t float_to_bf16_rn(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FFFu; // canonical qNaN matching CUDA __float2bfloat16_rn
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline float bf16_to_float(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Dual-rail 50/50 split helper (RSBAL=1): balances payload equally across Rail 0 (rocep1s0f0)
// and Rail 1 (roceP2p1s0f0) so both 109 Gb/s PCIe Gen5 x4 ConnectX-7 domains unlock full 196 Gb/s.
inline bool dual_rail_split_bytes(
    size_t nbytes, size_t stripe_thresh, bool force_dual_rail,
    size_t& rail0_bytes, size_t& rail1_bytes
) noexcept {
    if ((force_dual_rail || nbytes > stripe_thresh) && nbytes >= 2u) {
        rail0_bytes = nbytes / 2u;
        rail1_bytes = nbytes - rail0_bytes;
        return true;
    }
    rail0_bytes = nbytes;
    rail1_bytes = 0u;
    return false;
}

// 16B-aligned 4-quarter partitioning shared by Rabenseifner and Direct 2-Round RS+AG
// (Q0, Q1, Q2 have identical multiple-of-4 length; Q3 absorbs any exact scalar tail).
struct QuarterPartition {
    size_t q_off[5];
    size_t q_len[4];
    size_t h_off[2];
    size_t h_len[2];
};

inline QuarterPartition make_quarter_partition(size_t num_elems) noexcept {
    const size_t q_base = (num_elems / 4u) & ~static_cast<size_t>(3u);
    QuarterPartition p{};
    p.q_off[0] = 0u;
    p.q_off[1] = q_base;
    p.q_off[2] = 2u * q_base;
    p.q_off[3] = 3u * q_base;
    p.q_off[4] = num_elems;
    p.q_len[0] = p.q_off[1] - p.q_off[0];
    p.q_len[1] = p.q_off[2] - p.q_off[1];
    p.q_len[2] = p.q_off[3] - p.q_off[2];
    p.q_len[3] = p.q_off[4] - p.q_off[3];
    p.h_off[0] = p.q_off[0];
    p.h_off[1] = p.q_off[2];
    p.h_len[0] = p.q_off[2] - p.q_off[0];
    p.h_len[1] = p.q_off[4] - p.q_off[2];
    return p;
}

// General W-rank 16B-aligned partition for TP4 / TP6 collectives (W <= 6).
// When W == 4, matches make_quarter_partition() element-for-element.
struct RankPartition {
    int    world_size = 4;
    size_t q_off[7]{};
    size_t q_len[6]{};
};

inline RankPartition make_rank_partition(size_t num_elems, int world_size) noexcept {
    RankPartition p{};
    const int W = (world_size >= 1 && world_size <= 6) ? world_size : 4;
    p.world_size = W;
    const size_t align_mask = (W == 6 && num_elems >= 48u)
        ? ~static_cast<size_t>(7u)
        : ~static_cast<size_t>(3u);
    const size_t q_base = (num_elems / static_cast<size_t>(W)) & align_mask;
    for (int r = 0; r < W; ++r) {
        p.q_off[r] = static_cast<size_t>(r) * q_base;
    }
    p.q_off[W] = num_elems;
    for (int r = 0; r < W; ++r) {
        p.q_len[r] = p.q_off[r + 1] - p.q_off[r];
    }
    return p;
}

// Collision-free 1-factorization of K_W for even W (W=2,4,6), phase in [0..W-2].
// Preserves exact XOR schedule for W=2,4 and uses the circle-method tournament
// schedule for W=6 (mutually symmetric across all 5 phases, zero switch incast).
inline int kw_pairwise_partner(int self, int phase, int world_size) noexcept {
    if (world_size == 4 || world_size == 2) {
        return self ^ (phase + 1);
    }
    const int m = world_size - 1; // 5 for W=6
    if (self == m) return phase;
    if (self == phase) return m;
    return (2 * phase - self + 2 * m) % m;
}

// Inline NEON-accelerated (when compiled with host C++ on aarch64) bit-exact primitives
// shared by src/rdma_direct4.cpp and host unit tests.
inline void add_f32_exact_impl(const float* a, const float* b, float* dst, size_t n) noexcept {
    size_t i = 0;
#if defined(__aarch64__) && !defined(__CUDACC__)
    for (; i + 16u <= n; i += 16u) {
        float32x4_t a0 = vld1q_f32(a + i);
        float32x4_t b0 = vld1q_f32(b + i);
        float32x4_t a1 = vld1q_f32(a + i + 4u);
        float32x4_t b1 = vld1q_f32(b + i + 4u);
        float32x4_t a2 = vld1q_f32(a + i + 8u);
        float32x4_t b2 = vld1q_f32(b + i + 8u);
        float32x4_t a3 = vld1q_f32(a + i + 12u);
        float32x4_t b3 = vld1q_f32(b + i + 12u);
        vst1q_f32(dst + i,       vaddq_f32(a0, b0));
        vst1q_f32(dst + i + 4u,  vaddq_f32(a1, b1));
        vst1q_f32(dst + i + 8u,  vaddq_f32(a2, b2));
        vst1q_f32(dst + i + 12u, vaddq_f32(a3, b3));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = a[i] + b[i];
    }
}

// Exact canonical 4-rank FP32 sum: dst[i] = (r0[i] + r1[i]) + (r2[i] + r3[i])
inline void add4_f32_exact_impl(
    const float* r0, const float* r1, const float* r2, const float* r3,
    float* dst, size_t n
) noexcept {
    size_t i = 0;
#if defined(__aarch64__) && !defined(__CUDACC__)
    for (; i + 8u <= n; i += 8u) {
        float32x4_t s01_0 = vaddq_f32(vld1q_f32(r0 + i),      vld1q_f32(r1 + i));
        float32x4_t s23_0 = vaddq_f32(vld1q_f32(r2 + i),      vld1q_f32(r3 + i));
        float32x4_t s01_1 = vaddq_f32(vld1q_f32(r0 + i + 4u), vld1q_f32(r1 + i + 4u));
        float32x4_t s23_1 = vaddq_f32(vld1q_f32(r2 + i + 4u), vld1q_f32(r3 + i + 4u));
        vst1q_f32(dst + i,      vaddq_f32(s01_0, s23_0));
        vst1q_f32(dst + i + 4u, vaddq_f32(s01_1, s23_1));
    }
    for (; i + 4u <= n; i += 4u) {
        float32x4_t s01 = vaddq_f32(vld1q_f32(r0 + i), vld1q_f32(r1 + i));
        float32x4_t s23 = vaddq_f32(vld1q_f32(r2 + i), vld1q_f32(r3 + i));
        vst1q_f32(dst + i, vaddq_f32(s01, s23));
    }
#endif
    for (; i < n; ++i) {
        const float s01 = r0[i] + r1[i];
        const float s23 = r2[i] + r3[i];
        dst[i] = s01 + s23;
    }
}

// Exact canonical 6-rank FP32 sum: dst[i] = (r0[i] + r1[i]) + ((r2[i] + r3[i]) + (r4[i] + r5[i]))
inline void add6_f32_exact_impl(
    const float* r0, const float* r1, const float* r2,
    const float* r3, const float* r4, const float* r5,
    float* dst, size_t n
) noexcept {
    size_t i = 0;
#if defined(__aarch64__) && !defined(__CUDACC__)
    for (; i + 4u <= n; i += 4u) {
        float32x4_t s01  = vaddq_f32(vld1q_f32(r0 + i), vld1q_f32(r1 + i));
        float32x4_t s23  = vaddq_f32(vld1q_f32(r2 + i), vld1q_f32(r3 + i));
        float32x4_t s45  = vaddq_f32(vld1q_f32(r4 + i), vld1q_f32(r5 + i));
        float32x4_t s2345 = vaddq_f32(s23, s45);
        vst1q_f32(dst + i, vaddq_f32(s01, s2345));
    }
#endif
    for (; i < n; ++i) {
        const float s01   = r0[i] + r1[i];
        const float s23   = r2[i] + r3[i];
        const float s45   = r4[i] + r5[i];
        const float s2345 = s23 + s45;
        dst[i] = s01 + s2345;
    }
}

inline void f32_to_bf16_rn_vec_impl(const float* src, uint16_t* dst, size_t n) noexcept {
    size_t i = 0;
#if defined(__aarch64__) && !defined(__CUDACC__)
    const uint32x4_t v_abs_mask = vdupq_n_u32(0x7FFFFFFFu);
    const uint32x4_t v_inf      = vdupq_n_u32(0x7F800000u);
    const uint32x4_t v_bias     = vdupq_n_u32(0x7FFFu);
    const uint32x4_t v_one      = vdupq_n_u32(1u);
    const uint16x4_t v_qnan     = vdup_n_u16(0x7FFFu);
    for (; i + 8u <= n; i += 8u) {
        uint32x4_t u0 = vld1q_u32(reinterpret_cast<const uint32_t*>(src + i));
        uint32x4_t u1 = vld1q_u32(reinterpret_cast<const uint32_t*>(src + i + 4u));
        uint32x4_t nan0 = vcgtq_u32(vandq_u32(u0, v_abs_mask), v_inf);
        uint32x4_t nan1 = vcgtq_u32(vandq_u32(u1, v_abs_mask), v_inf);
        uint32x4_t lsb0 = vandq_u32(vshrq_n_u32(u0, 16), v_one);
        uint32x4_t lsb1 = vandq_u32(vshrq_n_u32(u1, 16), v_one);
        uint16x4_t b0 = vshrn_n_u32(vaddq_u32(vaddq_u32(u0, v_bias), lsb0), 16);
        uint16x4_t b1 = vshrn_n_u32(vaddq_u32(vaddq_u32(u1, v_bias), lsb1), 16);
        b0 = vbsl_u16(vmovn_u32(nan0), v_qnan, b0);
        b1 = vbsl_u16(vmovn_u32(nan1), v_qnan, b1);
        vst1q_u16(dst + i, vcombine_u16(b0, b1));
    }
    for (; i + 4u <= n; i += 4u) {
        uint32x4_t u0 = vld1q_u32(reinterpret_cast<const uint32_t*>(src + i));
        uint32x4_t nan0 = vcgtq_u32(vandq_u32(u0, v_abs_mask), v_inf);
        uint32x4_t lsb0 = vandq_u32(vshrq_n_u32(u0, 16), v_one);
        uint16x4_t b0 = vshrn_n_u32(vaddq_u32(vaddq_u32(u0, v_bias), lsb0), 16);
        b0 = vbsl_u16(vmovn_u32(nan0), v_qnan, b0);
        vst1_u16(dst + i, b0);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = float_to_bf16_rn(src[i]);
    }
}

inline void bf16_to_f32_vec_impl(const uint16_t* src, float* dst, size_t n) noexcept {
    size_t i = 0;
#if defined(__aarch64__) && !defined(__CUDACC__)
    for (; i + 8u <= n; i += 8u) {
        uint16x8_t b = vld1q_u16(src + i);
        uint32x4_t u0 = vshll_n_u16(vget_low_u16(b), 16);
        uint32x4_t u1 = vshll_n_u16(vget_high_u16(b), 16);
        vst1q_u32(reinterpret_cast<uint32_t*>(dst + i), u0);
        vst1q_u32(reinterpret_cast<uint32_t*>(dst + i + 4u), u1);
    }
    for (; i + 4u <= n; i += 4u) {
        uint16x4_t b = vld1_u16(src + i);
        vst1q_u32(reinterpret_cast<uint32_t*>(dst + i), vshll_n_u16(b, 16));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = bf16_to_float(src[i]);
    }
}

// Strictly lossless (0-ULP bit-exact) SIMD-accelerated host primitives (compiled with host g++/NEON):
//   - ds41_add_f32_exact:      dst[i] = a[i] + b[i] (preserves exact operand order a + b)
//   - ds41_add4_f32_exact:     dst[i] = (r0[i] + r1[i]) + (r2[i] + r3[i])
//   - ds41_or_u16_exact:       dst[i] = a[i] | b[i] (disjoint BF16 gather bitwise OR)
//   - ds41_f32_to_bf16_rn_vec: dst[i] = float_to_bf16_rn(src[i])
//   - ds41_bf16_to_f32_vec:    dst[i] = bf16_to_float(src[i])
void ds41_add_f32_exact(const float* a, const float* b, float* dst, size_t n) noexcept;
void ds41_add4_f32_exact(const float* r0, const float* r1, const float* r2, const float* r3, float* dst, size_t n) noexcept;
void ds41_add6_f32_exact(
    const float* r0, const float* r1, const float* r2,
    const float* r3, const float* r4, const float* r5,
    float* dst, size_t n
) noexcept;
void ds41_or_u16_exact(const uint16_t* a, const uint16_t* b, uint16_t* dst, size_t n) noexcept;
void ds41_f32_to_bf16_rn_vec(const float* src, uint16_t* dst, size_t n) noexcept;
void ds41_bf16_to_f32_vec(const uint16_t* src, float* dst, size_t n) noexcept;

class DualRailRoceLink {
public:
    static constexpr size_t kSingleRailThresholdBytes = 16384;

    DualRailRoceLink() = default;
    ~DualRailRoceLink();

    DualRailRoceLink(const DualRailRoceLink&) = delete;
    DualRailRoceLink& operator=(const DualRailRoceLink&) = delete;

    bool connect(const DualRailConfig& cfg);
    void disconnect();

    // Full-duplex simultaneous exchange (mirrors 1 Direct-4 AllReduce hop).
    // Payloads <= stripe_threshold stay on Rail 0 unless `force_dual_rail` is true;
    // dual-rail payloads split 50/50 across Rail 0 and Rail 1 (`RSBAL=1`).
    bool exchange_full_duplex(size_t nbytes, uint32_t seq, bool force_dual_rail = false);

    // Split non-blocking post + wait so 4-rank Direct 2-Round RS+AG can pipeline
    // all 3 peer QPs (rank^1, rank^2, rank^3) concurrently in a single network round.
    bool post_exchange_full_duplex(size_t nbytes, uint32_t seq, bool force_dual_rail = false);
    bool wait_exchange_full_duplex();

    void set_profile_skew(bool enabled) noexcept { profile_skew_ = enabled; }
    bool profile_skew_enabled() const noexcept { return profile_skew_; }
    HopSkewSample last_hop_skew() const noexcept { return last_skew_; }

    // Zero-copy Direct-to-Wire registered MR buffer accessors so kernel
    // epilogues write straight into RDMA-registered memory without an extra
    // DRAM copy before RoCE dispatch.
    // Receive buffer is double-buffered into 2 disjoint slots indexed by the
    // internal monotonically-incrementing wire generation (wire_gen_ & 1),
    // independent of caller-supplied seq, so exchange N+1 from peer never
    // overwrites slot (N & 1) while local rank reduces N.
    uint8_t* direct_wire_send_ptr() const noexcept { return tx_buf_; }
    uint8_t* direct_wire_recv_ptr() const noexcept { return rx_buf(); }
    uint8_t* direct_wire_recv_base() const noexcept { return rx_buf_; }
    size_t   direct_wire_recv_offset() const noexcept { return static_cast<size_t>(last_rx_slot_) * rx_slot_stride_; }
    uint8_t* direct_wire_recv_ptr(uint32_t wire_gen) const noexcept {
        return rx_buf_ ? (rx_buf_ + static_cast<size_t>(wire_gen & 1u) * rx_slot_stride_) : nullptr;
    }
    size_t   direct_wire_capacity_bytes() const noexcept { return buf_bytes_; }
    bool     using_custom_allocator() const noexcept { return used_custom_alloc_; }

    // Direct-to-Wire BF16 AllReduce hop:
    //   Caller writes local BF16 partial sum into direct_wire_send_ptr()[0..nbytes).
    //   Exchanges over RoCE (single-rail <= 16 KiB, dual-rail > 16 KiB) into the
    //   next alternating wire-generation receive slot (last_wire_gen() & 1) and
    //   accumulates exact FP32->BF16 RNE sum into rx_buf()[0..nbytes)
    //   while leaving direct_wire_send_ptr() unmodified.
    bool allreduce_direct_wire_bf16(size_t nbytes, uint32_t seq = 0);

    // Direct-to-Wire Sequence-Parallel BF16 ReduceScatter hop:
    //   Caller writes local BF16 slice into direct_wire_send_ptr()[0..nbytes).
    //   Exchanges over RoCE (single-rail <= 16 KiB, dual-rail > 16 KiB) into the
    //   next alternating wire-generation receive slot (last_wire_gen() & 1) and
    //   accumulates exact FP32->BF16 RNE reduced slice into rx_buf()[0..nbytes).
    bool sp_reduce_scatter_direct_wire(size_t nbytes, uint32_t seq = 0);

    // Pass 6E: Zero-Copy Direct-MR RDMA-Write + inline completion flag on dedicated ring RC QPs.
    // Registers a single coherent slab (e.g. cuMemCreate HOST_NUMA) on both rail PDs,
    // binds the peer's remote slab MR info, and posts chained
    // [RDMA_WRITE(data) -> RDMA_WRITE(INLINE 8B seq flag)] with zero CPU memcpy!
    bool register_direct_slab(
        void* slab_ptr, size_t slab_bytes, uint64_t layout_checksum,
        DirectSlabMrInfo* local_info_out
    );
    bool bind_remote_direct_slab(const DirectSlabMrInfo& remote_info);
    void deregister_direct_slab();
    bool direct_slab_ready() const noexcept { return direct_slab_ready_; }

    // Posts chained [optional RDMA_WRITE(data) + RDMA_WRITE(INLINE 8B flag_val)] on rail (0 or 1).
    // `wr_id` is echoed back by `poll_direct_send_cq()` when the signaled flag WR completes.
    bool post_direct_write_with_flag(
        uint32_t rail,
        size_t local_data_off,
        size_t remote_data_off,
        size_t data_bytes,
        size_t remote_flag_off,
        uint64_t flag_val,
        uint64_t wr_id
    );

    // Non-blocking poll of dedicated ring send CQ on `rail` (0 or 1).
    // Returns >= 0 number of successful CQEs popped into `wr_ids_out[0..max_cqes)`,
    // or -1 on CQ poll error / failed WC status (also poisons the link).
    int poll_direct_send_cq(uint32_t rail, uint64_t* wr_ids_out, int max_cqes);

    // Pass 16J Target 2: Dedicated Rail-0 One-Sided RDMA Control Channel.
    // Unidirectional Rank-0 -> Worker low-latency control broadcast (`RDMA_WRITE_WITH_IMM`,
    // `IBV_SEND_INLINE` for <= 256 B packets), 100% isolated from data-plane QPs/CQs.
    bool ctrl_ready() const noexcept;
    int  ctrl_comp_fd() const noexcept;
    bool post_ctrl_send(const void* data, size_t nbytes, uint32_t seq);
    bool wait_ctrl_send(uint32_t expected_seq, int timeout_ms = 5000);
    // Non-blocking poll on worker: returns 1 if message ready, 0 if empty, -1 on error/mismatch.
    int  try_poll_ctrl_recv(uint32_t expected_seq, const uint8_t** data_out, size_t* len_out);
    bool arm_ctrl_recv_notify();
    void ack_ctrl_recv_events();

    // Resolves DS41_ROCE_QP_TIMEOUT env var (default 10 = 4.19 ms, clamped to [6, 20]).
    static uint8_t resolve_qp_timeout_env() noexcept;
    // Resolves DS41_RDMA_TRAFFIC_CLASS env var (default 0, integer 0..255).
    static uint8_t resolve_traffic_class_env(bool warn_on_invalid = false) noexcept;

    uint8_t* tx_buf() const noexcept { return tx_buf_; }
    // Returns the active receive slot for the most recent completed exchange (slot 0 before first exchange).
    uint8_t* rx_buf() const noexcept {
        return rx_buf_ ? (rx_buf_ + static_cast<size_t>(last_rx_slot_) * rx_slot_stride_) : nullptr;
    }
    uint32_t last_wire_seq() const noexcept { return last_wire_seq_; }
    uint32_t last_wire_gen() const noexcept { return last_wire_gen_; }
    bool     is_poisoned() const noexcept { return poisoned_.load(std::memory_order_acquire); }
    size_t   stripe_threshold_bytes() const noexcept { return stripe_thresh_; }
    void     set_stripe_threshold_bytes(size_t bytes) noexcept { stripe_thresh_ = bytes; }
    bool     uses_dual_rail(size_t nbytes) const noexcept { return nbytes > stripe_thresh_ && nbytes >= 2; }

private:
    struct RailState;
    RailState* r0_ = nullptr;
    RailState* r1_ = nullptr;
    uint8_t* tx_buf_ = nullptr;
    uint8_t* rx_buf_ = nullptr;
    size_t buf_bytes_ = 0;
    size_t rx_slot_stride_ = 0;
    size_t stripe_thresh_ = kSingleRailThresholdBytes;
    uint32_t wire_gen_ = 0;
    uint32_t last_wire_gen_ = 0;
    uint32_t last_wire_seq_ = 0;
    uint32_t last_rx_slot_ = 0;
    std::atomic<bool> poisoned_{false};
    bool in_flight_ = false;
    bool in_flight_dual_ = false;
    size_t in_flight_nbytes_ = 0;
    uint32_t in_flight_gen_ = 0;
    uint32_t in_flight_seq_ = 0;
    bool profile_skew_ = false;
    std::chrono::steady_clock::time_point post_tp_{};
    HopSkewSample last_skew_{};
    void (*free_fn_)(void*) = nullptr;
    bool used_custom_alloc_ = false;
    bool direct_slab_ready_ = false;
    uint64_t local_slab_checksum_ = 0;
};

} // namespace ds41::comm
