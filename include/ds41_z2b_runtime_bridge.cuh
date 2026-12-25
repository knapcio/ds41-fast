#pragma once

// ============================================================================
// include/ds41_z2b_runtime_bridge.cuh — Pass 15N/15S Lossless 0-ULP Z2B-MXFP8
//   Runtime Integration Bridge for Ds41Tp4Runtime (Blackwell GB10 sm_121a)
//
// Pass 39F: DS41_Z2B_SELECTIVE defaults on with ALL_DENSE. Main-model wq_b
// and wo_a stay raw alongside sharded QKV and shared W1/W3. Keep the indexer,
// wo_b, shared W2 and independent DSpark projections. Set SELECTIVE=0 to
// restore the full Pass 15S policy and its memory estimates below.
//
// Historical GB10 silicon gating policy (cold-L2 verified on NVIDIA GB10 sm_121a):
//   Only matrices and batch ranges that are BOTH 0-ULP bit-exact (0 / N diffs)
//   AND strictly faster than existing Pass 12/15I fused kernels are encoded and
//   dispatched via Z2B-MXFP8:
//     1. `wo_b`      [5120 x 2048] (40L, FP32 out, M = 1..48):
//          Saves -6.5..-9.7 us/L = -0.26..-0.39 ms/40L (with Wormhole wave sink).
//     2. `wq_b`      [8192 x 1280] (40L, BF16 + fused Tail-64 RoPE, M = 1..48):
//          Pass 15S `DS41_Z2B_ALL_DENSE=1` TIDE M_TILE=8/16 shared-smA Z2B:
//          Saves -3.1..-8.6 us/L = -0.12..-0.34 ms/40L (0 bit diffs!).
//     3. `wo_a`      [2x1024 x 4096] (40L, fused Block-32 FP8 Quant, M = 1..16):
//          Pass 15S `DS41_Z2B_ALL_DENSE=1` 256-CTA atomic last-CTA quant Z2B
//          (eliminates 64-CTA 1.33-wave tail!):
//          Saves -3.3..-4.6 us/L = -0.13..-0.18 ms/40L (0 bit diffs!).
//     4. `shared_w2` [5120 x 576]  (40L, FP32 out, M = 1..48):
//          Pass 15S `DS41_Z2B_ALL_DENSE=1` ODD_P TIDE M_TILE=8/16 Z2B (M=1..16)
//          + wide_allwarp (M=17..48), with devflag & Wormhole wave sync:
//          Saves -1.2..-2.0 us/L = -0.05..-0.08 ms/40L (0 bit diffs!).
//     5. `idx_wq_b`  [4096 x 1280] (8L, BF16 + fused Tail-64 RoPE, M = 1..48):
//          Pass 15S `DS41_Z2B_ALL_DENSE=1` + RIDES co-scheduled `idx_weights_proj`
//          (128+32 = 160 CTAs in 1 PDL grid):
//          Saves -11.77 us/L (-38.3%) = -0.094 ms/8L (0 bit diffs!).
//
//   Explicitly kept raw FP8 (verified faster raw on GB10):
//     - `shared_w1/w3` (144-CTA raw p12 / RIDES 240-CTA co-scheduled w/ router)
//     - `wq_a+wkv` shard (56-CTA narrow-N raw p12)
//
//   Memory & Safety Guarantees:
//     - Total extra GPU/unified RAM (`DS41_Z2B_ALL_DENSE=1`):
//         ~1.06 GiB/rank on rank 0 (~0.96 GiB on ranks 1..3) @ 6.48 b/w
//         (~1.16 GiB worst-case @ 7.15 b/w) — >5.2 GiB above 8 GiB hard floor!
//     - Controlled by `DS41_Z2B_MXFP8` (default 1; 0 disables all Z2B) and
//       `DS41_Z2B_ALL_DENSE` (default 1; 0 reverts to Pass 15N 3-matrix subset).
//     - Hard free-RAM floor guard (`DS41_Z2B_MIN_FREE_MIB`, default 8192 MiB):
//       if `all_dense` would dip below floor + 256 MiB margin, automatically
//       downgrades to Pass 15N selective subset before failing closed to raw FP8.
//     - Every uploaded Z2B tensor is verified at boot with zero-scratch GPU
//       `verify_z2b_roundtrip_gpu` against the authoritative GPU FP8 weights.
// ============================================================================

#include "ds41_config.h"
#include "ds41_tp_layout.hpp"
#include "ds41_z2b_mxfp8.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__)
#include "ds41_z2b_mxfp8.cuh"
#include <algorithm>
#include <chrono>
#include <vector>
#endif

namespace ds41::z2b {

enum class Z2bMatrixKind : uint32_t {
    WoB      = 0u,
    SharedW2 = 1u,
    IdxWqB   = 2u,
    WqB      = 3u,
    WoA      = 4u,
};

struct Z2bRuntimeConfig {
    bool     enabled          = true;             // DS41_Z2B_MXFP8 (default 1)
    bool     all_dense        = true;             // DS41_Z2B_ALL_DENSE (default 1; 0 => Pass 15N subset)
    bool     dspark_enabled   = true;             // DS41_DSPARK_Z2B (default 1; Pass 27C 0-ULP DSpark 3L Z2B)
    uint64_t min_free_ram_mib = 8192ULL;          // DS41_Z2B_MIN_FREE_MIB (8.0 GiB hard floor)
    uint64_t headroom_mib     = 256ULL;           // extra safety margin above floor + Z2B footprint
    double   max_size_ratio   = kDefaultMaxRatio; // DS41_Z2B_MAX_RATIO (0.96 default; 0.0 disables skip)
    unsigned encode_threads   = 0u;               // 0 => hardware_concurrency

    // Explicit source lists (e.g. single-projection benchmarks) retain their
    // requested coverage. Production initialization uses from_env().
    bool     selective        = false;
    bool     p37d_shared_w2   = false;

    static Z2bRuntimeConfig from_env(uint64_t runtime_floor_mib = 0ULL) noexcept {
        Z2bRuntimeConfig cfg{};
        cfg.min_free_ram_mib = ds41::resolve_min_free_ram_mib(runtime_floor_mib);
        if (const char* v = std::getenv("DS41_Z2B_MXFP8"); v && *v) {
            cfg.enabled = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("DS41_Z2B_ALL_DENSE"); v && *v) {
            cfg.all_dense = (std::atoi(v) != 0);
        }
        const char* selective_env = std::getenv("DS41_Z2B_SELECTIVE");
        cfg.selective = cfg.all_dense && (!selective_env || !*selective_env || std::atoi(selective_env) != 0);
        const char* p37d_env = std::getenv("DS41_Z2B_P37D_SHARED_W2");
        cfg.p37d_shared_w2 = (p37d_env && *p37d_env) ? std::atoi(p37d_env) != 0 : cfg.selective;
        if (const char* v = std::getenv("DS41_DSPARK_Z2B"); v && *v) {
            cfg.dspark_enabled = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("DS41_Z2B_MIN_FREE_MIB"); v && *v) {
            if (v[0] >= '0' && v[0] <= '9') {
                char* endp = nullptr;
                const unsigned long long parsed = std::strtoull(v, &endp, 10);
                if (endp && endp != v && *endp == '\0') {
                    cfg.min_free_ram_mib = static_cast<uint64_t>(parsed);
                }
            }
        }
        if (const char* v = std::getenv("DS41_Z2B_MAX_RATIO"); v && *v) {
            char* endp = nullptr;
            const double r = std::strtod(v, &endp);
            if (endp && endp != v && r >= 0.0 && r <= 1.0) {
                cfg.max_size_ratio = r;
            }
        }
        return cfg;
    }
};

// Empirically verified GB10 sm_121a 0-ULP decode dispatch policy.
inline constexpr uint32_t kZ2bWoaMaxM = 48u; // Pass 20C: 256-CTA weight-stationary Z2B wo_a extended to M <= 48

inline constexpr bool projection_enabled(Z2bMatrixKind kind, bool all_dense, bool selective) noexcept {
    return (kind != Z2bMatrixKind::WqB && kind != Z2bMatrixKind::WoA) || (all_dense && !selective);
}

inline constexpr bool use_p37d_shared_w2(bool enabled, int m, int n, int k, bool needs_epilogue) noexcept {
    return enabled && !needs_epilogue && m >= 1 && m <= 8 && n == 5120 && k == 576;
}

inline bool should_dispatch_decode(
    Z2bMatrixKind kind, uint32_t M, uint32_t N, uint32_t K, bool all_dense = true,
    bool selective = false
) noexcept {
    if (!projection_enabled(kind, all_dense, selective)) return false;
    if (!shape_ok(N, K, static_cast<uint32_t>(ScaleMode::Block32x32Raw8))) return false;
    if (kind == Z2bMatrixKind::WoA) {
        return (N >= 2048u) && (K >= 2048u) && ((K & 127u) == 0u) && (M >= 1u) && (M <= kZ2bWoaMaxM);
    }
    if (!should_compress_for_gb10_decode(N, K)) return false;
    switch (kind) {
        case Z2bMatrixKind::WoB:
            return (M >= 1u) && (M <= 48u);
        case Z2bMatrixKind::WqB:
            return ((K & 127u) == 0u) && (M >= 1u) && (M <= 48u);
        case Z2bMatrixKind::SharedW2:
            return all_dense ? ((M >= 1u) && (M <= 48u)) : ((M >= 17u) && (M <= 48u));
        case Z2bMatrixKind::IdxWqB:
            return all_dense ? ((M >= 1u) && (M <= 48u)) : ((M >= 33u) && (M <= 48u));
        case Z2bMatrixKind::WoA:
            return false;
    }
    return false;
}

// Overflow-safe check that allocating `need_mib` preserves `floor_mib + headroom_mib`.
inline bool ram_budget_allows(
    uint64_t avail_mib, uint64_t need_mib, uint64_t floor_mib, uint64_t headroom_mib = 256ULL
) noexcept {
    if (avail_mib <= floor_mib) return false;
    const uint64_t above_floor = avail_mib - floor_mib;
    if (above_floor <= headroom_mib) return false;
    return (above_floor - headroom_mib) >= need_mib;
}

// Read Linux `/proc/meminfo` MemAvailable in MiB (returns 0 on failure -> fail-closed!).
inline uint64_t read_mem_available_mib() noexcept {
#if defined(__linux__)
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0ULL;
    char line[256];
    uint64_t kb = 0ULL;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long v = 0ULL;
            if (std::sscanf(line + 13, "%llu", &v) == 1) {
                kb = static_cast<uint64_t>(v);
            }
            break;
        }
    }
    std::fclose(f);
    return kb / 1024ULL;
#else
    return 0ULL;
#endif
}

struct Z2bBridgeStats {
    bool     active                = false;
    bool     all_dense_active      = false;
    bool     disabled_by_env       = false;
    bool     disabled_by_ram_floor = false;
    bool     disabled_by_error     = false;
    uint32_t encoded_wo_b          = 0u;
    uint32_t encoded_wq_b          = 0u;
    uint32_t encoded_wo_a          = 0u;
    uint32_t encoded_shared_w2     = 0u;
    uint32_t encoded_idx_wq_b      = 0u;
    uint32_t encoded_dspark_total  = 0u;
    size_t   dspark_raw_bytes      = 0u;
    size_t   dspark_z2b_bytes      = 0u;
    uint32_t skipped_ratio         = 0u;
    size_t   raw_bytes_total       = 0u;
    size_t   z2b_bytes_total       = 0u;
    uint64_t boot_mem_avail_mib    = 0ULL;
    double   encode_ms             = 0.0;
    double   verify_ms             = 0.0;
};

#if defined(__CUDACC__)

// Self-contained GPU runtime bridge owned by Ds41Tp4Runtime.
struct RuntimeBridge {
    static constexpr uint32_t kWoaScratchMaxM    = kZ2bWoaMaxM;
    static constexpr uint32_t kWoaScratchMaxN    = 2048u;
    static constexpr uint32_t kWoaScratchMaxBlks = kWoaScratchMaxN >> 5u; // 64

    struct MatrixSlot {
        Z2bDeviceTensor dev{};
        uint32_t        row_off = 0u;
        uint32_t        col_off = 0u;

        bool valid() const noexcept { return dev.valid(); }
    };

    struct LayerSlots {
        MatrixSlot wo_b;
        MatrixSlot wq_b;
        MatrixSlot wo_a;
        MatrixSlot shared_w2;
        MatrixSlot idx_wq_b;
    };

    struct InitSource {
        int            layer_id      = -1;
        Z2bMatrixKind  kind          = Z2bMatrixKind::WoB;
        const uint8_t* d_weight      = nullptr;
        const uint8_t* d_scale       = nullptr;
        uint32_t       N             = 0u;
        uint32_t       K             = 0u;
        uint32_t       src_cols      = 0u;  // full matrix row stride (>= K)
        uint32_t       row_off       = 0u;  // row slice offset (multiple of 32)
        uint32_t       col_off       = 0u;  // column slice offset (multiple of 32)
    };

    RuntimeBridge() = default;
    ~RuntimeBridge() { destroy(); }
    RuntimeBridge(const RuntimeBridge&) = delete;
    RuntimeBridge& operator=(const RuntimeBridge&) = delete;

    void destroy() noexcept {
        for (auto& ls : layers_) {
            free_z2b_tensor(ls.wo_b.dev);
            free_z2b_tensor(ls.wq_b.dev);
            free_z2b_tensor(ls.wo_a.dev);
            free_z2b_tensor(ls.shared_w2.dev);
            free_z2b_tensor(ls.idx_wq_b.dev);
        }
        layers_.clear();
        destroy_dspark();
        if (d_woa_scratch_bf16_) { cudaFree(d_woa_scratch_bf16_); d_woa_scratch_bf16_ = nullptr; }
        if (d_woa_blk_ctr_)      { cudaFree(d_woa_blk_ctr_);      d_woa_blk_ctr_      = nullptr; }
        active_           = false;
        all_dense_active_ = false;
        selective_active_ = false;
        p37d_shared_w2_   = false;
        stats_.active           = false;
        stats_.all_dense_active = false;
    }

    void destroy_dspark() noexcept {
        for (auto& ls : dspark_layers_) {
            free_z2b_tensor(ls.wo_b.dev);
            free_z2b_tensor(ls.wq_b.dev);
            free_z2b_tensor(ls.wo_a.dev);
            free_z2b_tensor(ls.shared_w2.dev);
            free_z2b_tensor(ls.idx_wq_b.dev);
        }
        dspark_layers_.clear();
        dspark_active_ = false;
        stats_.encoded_dspark_total = 0u;
        stats_.dspark_raw_bytes     = 0u;
        stats_.dspark_z2b_bytes     = 0u;
    }

    bool active() const noexcept { return active_; }
    bool all_dense_active() const noexcept { return all_dense_active_; }
    bool dspark_active() const noexcept { return dspark_active_; }
    const Z2bBridgeStats& stats() const noexcept { return stats_; }

    // Pre-carve shared memory attributes once at boot so the first CUDA Graph
    // capture on any M bucket never hits a lazy cudaFuncSetAttribute call.
    static void prewarm_kernel_attributes() noexcept {
        // wo_b: OUT_BF16=false, FMT=2 (WEFT + Block32x32 + even P), ESC_MODE in {0, 1}
        ptx::prefer_max_shared(z2b_mxfp8_decode_seq16_kernel<false, 1, true,  true,  0, 2>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_seq16_kernel<false, 1, true,  false, 0, 2>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_seq16_kernel<false, 1, true,  true,  1, 2>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_seq16_kernel<false, 1, true,  false, 1, 2>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<false, 4, 1, 0, 2, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<false, 4, 1, 0, 2, false>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<false, 4, 2, 0, 2, false>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<false, 4, 3, 0, 2, false>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<false, 4, 1, 1, 2, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<false, 4, 1, 1, 2, false>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<false, 4, 2, 1, 2, false>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<false, 4, 3, 1, 2, false>);
        // shared_w2: M=1..16 ODD_P TIDE smA + M=17..48 wide_allwarp
        ptx::prefer_max_shared(z2b_mxfp8_decode_tide_sma_kernel<false, 4,  8, 224u, 6, true, 0, 512, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_tide_sma_kernel<false, 4,  8, 224u, 6, true, 0, 512, false>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_tide_sma_kernel<false, 4, 16, 224u, 4, true, 0, 512, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_tide_sma_kernel<false, 4, 16, 224u, 4, true, 0, 512, false>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_tide_sma_kernel<false, 4,  8, 320u, 4, true, 0, 512, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_tide_sma_kernel<false, 4, 16, 320u, 4, true, 0, 512, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<false, 4, 2, 0, 1, false>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<false, 4, 3, 0, 1, false>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<false, 4, 2, 1, 1, false>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<false, 4, 3, 1, 1, false>);
        // wq_b (HEAD_DIM=512) & idx_wq_b (HEAD_DIM=128): M=1..16 TIDE smA + M=17..48 wide_allwarp+RoPE
        ptx::prefer_max_shared(z2b_mxfp8_decode_tide_sma_kernel<true, 4,  8, 256u, 6, false, 1, 512, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_tide_sma_kernel<true, 4,  8, 448u, 4, false, 1, 512, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_tide_sma_kernel<true, 4, 16, 256u, 4, false, 1, 512, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_tide_sma_kernel<true, 4, 16, 448u, 4, false, 1, 512, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_tide_sma_kernel<true, 4,  8, 256u, 6, false, 1, 128, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_tide_sma_kernel<true, 4,  8, 448u, 4, false, 1, 128, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<true, 4, 2, 0, 2, false>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<true, 4, 2, 1, 2, false>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<true, 4, 3, 0, 2, false>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_wide_allwarp_kernel<true, 4, 3, 1, 2, false>);
        // wo_a: 256-CTA atomic Block-32 FP8 quant (M=1..16); M=17..48 reuses prewarmed wide_allwarp<true,4,2/3,0/1,2,false>!
        ptx::prefer_max_shared(z2b_mxfp8_decode_woa_atomic_quant_kernel< 8,  640u, 16, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_woa_atomic_quant_kernel< 8, 1280u, 12, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_woa_atomic_quant_kernel< 8, 1600u,  8, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_woa_atomic_quant_kernel<16,  640u, 16, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_woa_atomic_quant_kernel<16, 1280u, 12, true>);
        ptx::prefer_max_shared(z2b_mxfp8_decode_woa_atomic_quant_kernel<16, 1600u,  8, true>);
        // RIDES co-scheduled idx_wq_b + idx_weights_proj (160 CTAs)
        ptx::prefer_max_shared(z2b_rides_idx_wqb_plus_iw_kernel< 8, 256u, 6, true>);
        ptx::prefer_max_shared(z2b_rides_idx_wqb_plus_iw_kernel< 8, 448u, 4, true>);
        ptx::prefer_max_shared(z2b_rides_idx_wqb_plus_iw_kernel<16, 256u, 4, true>);
        ptx::prefer_max_shared(z2b_rides_idx_wqb_plus_iw_kernel<16, 448u, 4, true>);
    }

    static bool source_eligible(const InitSource& src, bool all_dense, bool selective = false) noexcept {
        if (!projection_enabled(src.kind, all_dense, selective)) return false;
        if (!src.d_weight || !src.d_scale) return false;
        if (!shape_ok(src.N, src.K, static_cast<uint32_t>(ScaleMode::Block32x32Raw8))) return false;
        if (src.src_cols < src.K || (src.src_cols & 31u) != 0u ||
            (src.col_off & 31u) != 0u || (src.row_off & 31u) != 0u) return false;
        if (src.col_off + src.K > src.src_cols) return false;
        if (src.kind == Z2bMatrixKind::WoA) {
            return (src.N >= 2048u) && (src.K >= 2048u) && ((src.K & 127u) == 0u);
        }
        if (src.kind == Z2bMatrixKind::WqB) {
            return should_compress_for_gb10_decode(src.N, src.K) && ((src.K & 127u) == 0u);
        }
        return should_compress_for_gb10_decode(src.N, src.K);
    }

    // Boot-time encode + GPU 0-bit-diff round-trip verification for a list of
    // candidate FP8 weights. Always fail-closed: returns true if Z2B is active
    // on >= 1 tensor, false if disabled/OOM/verification failed.
    bool init_from_sources(
        const std::vector<InitSource>& sources,
        int num_layers,
        int rank,
        cudaStream_t stream,
        const Z2bRuntimeConfig& cfg = Z2bRuntimeConfig::from_env()
    ) noexcept {
        destroy();
        stats_ = Z2bBridgeStats{};

        if (!cfg.enabled) {
            stats_.disabled_by_env = true;
            return false;
        }
        if (sources.empty() || num_layers <= 0) {
            return false;
        }

        // 1. Estimate conservative RAM requirement & enforce hard 8 GiB free-RAM floor.
        //    If all_dense exceeds headroom, gracefully fall back to Pass 15N selective subset.
        auto estimate_for = [&](bool use_all_dense, size_t& est_raw, size_t& max_w, size_t& max_s,
                                bool& any_strided, bool& any_woa) {
            est_raw = 0u; max_w = 0u; max_s = 0u; any_strided = false; any_woa = false;
            for (const auto& src : sources) {
                if (!source_eligible(src, use_all_dense, cfg.selective)) continue;
                const size_t wb = static_cast<size_t>(src.N) * src.K;
                const size_t sb = raw_scale_byte_count(src.N, src.K, ScaleMode::Block32x32Raw8);
                est_raw += wb + sb;
                if (wb > max_w) max_w = wb;
                if (sb > max_s) max_s = sb;
                if (src.col_off != 0u || src.src_cols != src.K) any_strided = true;
                if (src.kind == Z2bMatrixKind::WoA) any_woa = true;
            }
        };

        bool   eff_all_dense = cfg.all_dense;
        size_t est_raw_bytes = 0u, max_w_bytes = 0u, max_s_bytes = 0u;
        bool   any_strided   = false, any_woa = false;
        estimate_for(eff_all_dense, est_raw_bytes, max_w_bytes, max_s_bytes, any_strided, any_woa);
        if (est_raw_bytes == 0u) return false;

        const uint64_t avail_mib = read_mem_available_mib();
        stats_.boot_mem_avail_mib = avail_mib;
        // Conservative upper bound: 0.92 * raw_bytes + 32 MiB temporary staging during boot
        auto need_mib_for = [](size_t raw_b) noexcept -> uint64_t {
            const size_t est = (raw_b * 92u) / 100u + (32ULL << 20);
            return (est + (1ULL << 20) - 1ULL) >> 20;
        };
        uint64_t need_mib = need_mib_for(est_raw_bytes);
        if (!ram_budget_allows(avail_mib, need_mib, cfg.min_free_ram_mib, cfg.headroom_mib)) {
            if (eff_all_dense) {
                // Gracefully downgrade to Pass 15N selective subset (wo_b + shared_w2 + idx_wq_b)
                const uint64_t need_all_mib = need_mib;
                eff_all_dense = false;
                estimate_for(false, est_raw_bytes, max_w_bytes, max_s_bytes, any_strided, any_woa);
                need_mib = need_mib_for(est_raw_bytes);
                // On whichever rank it is: all ranks wait for the slowest one.
                std::fprintf(stderr,
                             "[ds41_z2b] rank=%d WARNING: packs only some matrices, decode is slower on every rank (MemAvailable=%llu MiB < floor=%llu + need=%llu + margin=%llu MiB)\n",
                             rank,
                             static_cast<unsigned long long>(avail_mib),
                             static_cast<unsigned long long>(cfg.min_free_ram_mib),
                             static_cast<unsigned long long>(need_all_mib),
                             static_cast<unsigned long long>(cfg.headroom_mib));
            }
            if (est_raw_bytes == 0u ||
                !ram_budget_allows(avail_mib, need_mib, cfg.min_free_ram_mib, cfg.headroom_mib)) {
                stats_.disabled_by_ram_floor = true;
                std::fprintf(stderr,
                             "[ds41_z2b] rank=%d WARNING: skipped, decode is slower on every rank (MemAvailable=%llu MiB < floor=%llu + need=%llu + margin=%llu MiB); using raw FP8\n",
                             rank,
                             static_cast<unsigned long long>(avail_mib),
                             static_cast<unsigned long long>(cfg.min_free_ram_mib),
                             static_cast<unsigned long long>(need_mib),
                             static_cast<unsigned long long>(cfg.headroom_mib));
                return false;
            }
        }

        // 2. Allocate reusable temporary boot buffers + dedicated wo_a atomic quant scratch (64.25 KiB).
        uint32_t* d_err_cnt = nullptr;
        uint8_t*  d_tmp_w   = nullptr;
        uint8_t*  d_tmp_s   = nullptr;
        auto cleanup_tmp = [&]() noexcept {
            if (d_tmp_s)   { cudaFree(d_tmp_s);   d_tmp_s   = nullptr; }
            if (d_tmp_w)   { cudaFree(d_tmp_w);   d_tmp_w   = nullptr; }
            if (d_err_cnt) { cudaFree(d_err_cnt); d_err_cnt = nullptr; }
        };

        auto fail_closed = [&](const char* reason, int layer_id, uint32_t errs) noexcept -> bool {
            (void)cudaGetLastError();
            cleanup_tmp();
            destroy();
            stats_.disabled_by_error = true;
            std::fprintf(stderr,
                         "[ds41_z2b] rank=%d FAIL-CLOSED (%s, layer=%d, errs=%u); falling back to raw FP8\n",
                         rank, reason, layer_id, errs);
            return false;
        };

        if (cudaMalloc(&d_err_cnt, sizeof(uint32_t)) != cudaSuccess) {
            return fail_closed("cudaMalloc d_err_cnt", -1, 0u);
        }
        if (any_strided) {
            if (cudaMalloc(&d_tmp_w, max_w_bytes) != cudaSuccess ||
                cudaMalloc(&d_tmp_s, max_s_bytes) != cudaSuccess) {
                return fail_closed("cudaMalloc strided verify scratch", -1, 0u);
            }
        }
        if (any_woa) {
            const size_t scr_bytes = static_cast<size_t>(kWoaScratchMaxM) * kWoaScratchMaxN * sizeof(__nv_bfloat16);
            const size_t ctr_bytes = static_cast<size_t>(kWoaScratchMaxBlks) * sizeof(uint32_t);
            if (cudaMalloc(&d_woa_scratch_bf16_, scr_bytes) != cudaSuccess ||
                cudaMalloc(&d_woa_blk_ctr_, ctr_bytes) != cudaSuccess ||
                cudaMemsetAsync(d_woa_blk_ctr_, 0, ctr_bytes, stream) != cudaSuccess) {
                return fail_closed("cudaMalloc wo_a atomic quant scratch", -1, 0u);
            }
        }

        std::vector<uint8_t> h_w;
        std::vector<uint8_t> h_s;
        try {
            h_w.resize(max_w_bytes);
            h_s.resize(max_s_bytes);
            layers_.resize(static_cast<size_t>(num_layers));
        } catch (...) {
            return fail_closed("host staging allocation", -1, 0u);
        }

        Z2bEncodeOptions enc_opts{};
        enc_opts.threads               = cfg.encode_threads;
        enc_opts.max_size_ratio        = cfg.max_size_ratio;
        enc_opts.weft_interleave       = true;
        enc_opts.allow_delta4_scales   = false;
        enc_opts.verify_host_roundtrip = false;

        for (const auto& src : sources) {
            if (src.layer_id < 0 || src.layer_id >= num_layers) continue;
            if (!source_eligible(src, eff_all_dense, cfg.selective)) continue;

            const size_t wb = static_cast<size_t>(src.N) * src.K;
            const size_t sb = raw_scale_byte_count(src.N, src.K, ScaleMode::Block32x32Raw8);
            const uint32_t kb_src = src.src_cols >> 5u;
            const uint8_t* d_src_w = src.d_weight + static_cast<size_t>(src.row_off) * src.src_cols;
            const uint8_t* d_src_s = src.d_scale  + static_cast<size_t>(src.row_off >> 5u) * kb_src;
            const bool is_strided  = (src.col_off != 0u) || (src.src_cols != src.K);

            cudaError_t st = cudaSuccess;
            if (!is_strided) {
                st = cudaMemcpyAsync(h_w.data(), d_src_w, wb, cudaMemcpyDeviceToHost, stream);
                if (st == cudaSuccess) {
                    st = cudaMemcpyAsync(h_s.data(), d_src_s, sb, cudaMemcpyDeviceToHost, stream);
                }
            } else {
                const uint32_t kb_dst = src.K >> 5u;
                const uint32_t kb_off = src.col_off >> 5u;
                st = cudaMemcpy2DAsync(
                    h_w.data(), src.K,
                    d_src_w + src.col_off, src.src_cols,
                    src.K, src.N, cudaMemcpyDeviceToHost, stream);
                if (st == cudaSuccess) {
                    st = cudaMemcpy2DAsync(
                        h_s.data(), kb_dst,
                        d_src_s + kb_off, kb_src,
                        kb_dst, src.N >> 5u, cudaMemcpyDeviceToHost, stream);
                }
            }
            if (st == cudaSuccess) st = cudaStreamSynchronize(stream);
            if (st != cudaSuccess) {
                return fail_closed("D2H weight copy", src.layer_id, 0u);
            }

            Z2bBlob blob;
            const auto t_enc0 = std::chrono::steady_clock::now();
            const bool enc_ok = encode_mxfp8(
                h_w.data(), h_s.data(), src.N, src.K, ScaleMode::Block32x32Raw8, enc_opts, blob);
            const auto t_enc1 = std::chrono::steady_clock::now();
            stats_.encode_ms += std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();

            if (!enc_ok) {
                return fail_closed("encode_mxfp8 error", src.layer_id, 0u);
            }
            if (!blob.compressed) {
                stats_.skipped_ratio++;
                continue;
            }

            MatrixSlot slot{};
            slot.row_off = src.row_off;
            slot.col_off = src.col_off;
            st = upload_z2b_tensor(blob, slot.dev);
            if (st != cudaSuccess) {
                free_z2b_tensor(slot.dev);
                return fail_closed("upload_z2b_tensor OOM/error", src.layer_id, 0u);
            }

            // Authoritative GPU 0-bit-diff round-trip verification against device raw weights.
            const uint8_t* d_ref_w = d_src_w;
            const uint8_t* d_ref_s = d_src_s;
            if (is_strided) {
                const uint32_t kb_dst = src.K >> 5u;
                const uint32_t kb_off = src.col_off >> 5u;
                st = cudaMemcpy2DAsync(
                    d_tmp_w, src.K,
                    d_src_w + src.col_off, src.src_cols,
                    src.K, src.N, cudaMemcpyDeviceToDevice, stream);
                if (st == cudaSuccess) {
                    st = cudaMemcpy2DAsync(
                        d_tmp_s, kb_dst,
                        d_src_s + kb_off, kb_src,
                        kb_dst, src.N >> 5u, cudaMemcpyDeviceToDevice, stream);
                }
                if (st != cudaSuccess) {
                    free_z2b_tensor(slot.dev);
                    return fail_closed("D2D strided ref copy", src.layer_id, 0u);
                }
                d_ref_w = d_tmp_w;
                d_ref_s = d_tmp_s;
            }

            uint32_t vfy_errs = 0xFFFFFFFFu;
            const auto t_v0 = std::chrono::steady_clock::now();
            st = verify_z2b_roundtrip_gpu(slot.dev.view, d_ref_w, d_ref_s, stream, &vfy_errs, d_err_cnt);
            const auto t_v1 = std::chrono::steady_clock::now();
            stats_.verify_ms += std::chrono::duration<double, std::milli>(t_v1 - t_v0).count();

            if (st != cudaSuccess || vfy_errs != 0u) {
                free_z2b_tensor(slot.dev);
                return fail_closed("GPU round-trip verify mismatch", src.layer_id, vfy_errs);
            }

            LayerSlots& ls = layers_[static_cast<size_t>(src.layer_id)];
            switch (src.kind) {
                case Z2bMatrixKind::WoB:
                    free_z2b_tensor(ls.wo_b.dev);
                    ls.wo_b = slot;
                    stats_.encoded_wo_b++;
                    break;
                case Z2bMatrixKind::WqB:
                    free_z2b_tensor(ls.wq_b.dev);
                    ls.wq_b = slot;
                    stats_.encoded_wq_b++;
                    break;
                case Z2bMatrixKind::WoA:
                    free_z2b_tensor(ls.wo_a.dev);
                    ls.wo_a = slot;
                    stats_.encoded_wo_a++;
                    break;
                case Z2bMatrixKind::SharedW2:
                    free_z2b_tensor(ls.shared_w2.dev);
                    ls.shared_w2 = slot;
                    stats_.encoded_shared_w2++;
                    break;
                case Z2bMatrixKind::IdxWqB:
                    free_z2b_tensor(ls.idx_wq_b.dev);
                    ls.idx_wq_b = slot;
                    stats_.encoded_idx_wq_b++;
                    break;
            }
            stats_.raw_bytes_total += blob.stats.raw_total_bytes;
            stats_.z2b_bytes_total += slot.dev.bytes;
        }

        cleanup_tmp();

        const uint32_t total_encoded =
            stats_.encoded_wo_b + stats_.encoded_wq_b + stats_.encoded_wo_a +
            stats_.encoded_shared_w2 + stats_.encoded_idx_wq_b;
        if (total_encoded == 0u) {
            destroy();
            return false;
        }

        prewarm_kernel_attributes();
        active_                 = true;
        all_dense_active_       = eff_all_dense;
        selective_active_       = eff_all_dense && cfg.selective;
        p37d_shared_w2_         = eff_all_dense && cfg.p37d_shared_w2;
        stats_.active           = true;
        stats_.all_dense_active = eff_all_dense;

        if (rank == 0) {
            const double raw_mib = static_cast<double>(stats_.raw_bytes_total) / (1024.0 * 1024.0);
            const double z2b_mib = static_cast<double>(stats_.z2b_bytes_total) / (1024.0 * 1024.0);
            const double ratio   = (stats_.raw_bytes_total > 0u)
                                       ? (static_cast<double>(stats_.z2b_bytes_total) / static_cast<double>(stats_.raw_bytes_total))
                                       : 1.0;
            std::fprintf(stderr,
                         "[ds41_z2b] rank=0 ACTIVE (0-ULP verified, all_dense=%d selective=%d p37d_shared_w2=%d): wo_b=%u wq_b=%u wo_a=%u shared_w2=%u idx_wq_b=%u skipped=%u | "
                         "%.1f MiB -> %.1f MiB (ratio=%.4f) | enc=%.1f ms, gpu_vfy=%.1f ms (0 errs) | MemAvail=%llu MiB\n",
                         eff_all_dense ? 1 : 0, selective_active_ ? 1 : 0, p37d_shared_w2_ ? 1 : 0,
                         stats_.encoded_wo_b, stats_.encoded_wq_b, stats_.encoded_wo_a,
                         stats_.encoded_shared_w2, stats_.encoded_idx_wq_b,
                         stats_.skipped_ratio, raw_mib, z2b_mib, ratio,
                         stats_.encode_ms, stats_.verify_ms,
                         static_cast<unsigned long long>(avail_mib));
        }
        return true;
    }

    // Populate sources directly from Ds41ModelWeights-like objects.
    template <class WeightsT, class CfgT, class IsIdxFn>
    bool init_from_runtime_weights(
        const WeightsT& weights,
        const CfgT& cfg,
        int H,
        int idx_out_dim,
        int q_lora_rank,
        IsIdxFn&& is_idx_layer,
        cudaStream_t stream,
        const Z2bRuntimeConfig& zcfg = Z2bRuntimeConfig::from_env()
    ) noexcept {
        if (!zcfg.enabled) {
            destroy();
            stats_ = Z2bBridgeStats{};
            stats_.disabled_by_env = true;
            return false;
        }
        const int R       = weights.rank();
        const int W       = std::max(1, weights.world_size());
        const int start_l = std::max(0, cfg.start_layer);
        const int end_l   = std::max(start_l, cfg.end_layer);
        const auto shard  = ds41::tp::attn_shard(R, W);
        const int wqb_n   = shard.q_rows;
        const int woa_n   = shard.o_mid;

        std::vector<InitSource> sources;
        sources.reserve(static_cast<size_t>(end_l - start_l) * 5u);

        for (int L = start_l; L < end_l; ++L) {
            if (!weights.has_layer(L)) continue;
            const auto& lw = weights.layer(L);

            // 1. wo_b: [H, o_groups_local * 1024] slice (M = 1..48)
            if (lw.wo_b.valid() && lw.wo_b.rows == H && shard.has_wo_b(lw.wo_b.cols)) {
                InitSource s{};
                s.layer_id = L;
                s.kind     = Z2bMatrixKind::WoB;
                s.d_weight = lw.wo_b.weight;
                s.d_scale  = lw.wo_b.scale;
                s.N        = static_cast<uint32_t>(H);
                s.K        = static_cast<uint32_t>(shard.o_mid);
                s.src_cols = static_cast<uint32_t>(lw.wo_b.cols);
                s.row_off  = 0u;
                s.col_off  = static_cast<uint32_t>(shard.wo_b_col_off(lw.wo_b.cols));
                sources.push_back(s);
            }

            // 2. wq_b: [H_local * 512, 1280] slice (Pass 15S ALL_DENSE, M = 1..48)
            if (projection_enabled(Z2bMatrixKind::WqB, zcfg.all_dense, zcfg.selective) &&
                lw.wq_b.valid() && lw.wq_b.cols == q_lora_rank && wqb_n > 0) {
                const int wqb_row_off = shard.wq_b_off(lw.attn_sharded_in_pack);
                if (wqb_row_off >= 0 && wqb_row_off + wqb_n <= lw.wq_b.rows) {
                    InitSource s{};
                    s.layer_id = L;
                    s.kind     = Z2bMatrixKind::WqB;
                    s.d_weight = lw.wq_b.weight;
                    s.d_scale  = lw.wq_b.scale;
                    s.N        = static_cast<uint32_t>(wqb_n);
                    s.K        = static_cast<uint32_t>(q_lora_rank);
                    s.src_cols = static_cast<uint32_t>(lw.wq_b.cols);
                    s.row_off  = static_cast<uint32_t>(wqb_row_off);
                    s.col_off  = 0u;
                    sources.push_back(s);
                }
            }

            // 3. wo_a: [o_groups_local * 1024, 4096] slice (Pass 15S ALL_DENSE, M = 1..16)
            if (projection_enabled(Z2bMatrixKind::WoA, zcfg.all_dense, zcfg.selective) &&
                lw.wo_a.valid() && lw.wo_a.cols == 4096 && woa_n > 0 &&
                static_cast<uint32_t>(woa_n) <= kWoaScratchMaxN) {
                const int woa_row_off = shard.wo_a_off(lw.attn_sharded_in_pack);
                if (woa_row_off >= 0 && woa_row_off + woa_n <= lw.wo_a.rows) {
                    InitSource s{};
                    s.layer_id = L;
                    s.kind     = Z2bMatrixKind::WoA;
                    s.d_weight = lw.wo_a.weight;
                    s.d_scale  = lw.wo_a.scale;
                    s.N        = static_cast<uint32_t>(woa_n);
                    s.K        = 4096u;
                    s.src_cols = 4096u;
                    s.row_off  = static_cast<uint32_t>(woa_row_off);
                    s.col_off  = 0u;
                    sources.push_back(s);
                }
            }

            // 4. shared_w2: [H, I_shared] (M = 1..48 with ALL_DENSE; skip on ranks 1..3 if replicated!)
            const bool run_shared = (!lw.shared_replicated) || (R == 0);
            if (run_shared && lw.shared_w2.valid() && lw.shared_w2.rows == H &&
                lw.shared_w1.valid() && lw.shared_w2.cols == lw.shared_w1.rows) {
                InitSource s{};
                s.layer_id = L;
                s.kind     = Z2bMatrixKind::SharedW2;
                s.d_weight = lw.shared_w2.weight;
                s.d_scale  = lw.shared_w2.scale;
                s.N        = static_cast<uint32_t>(H);
                s.K        = static_cast<uint32_t>(lw.shared_w2.cols);
                s.src_cols = static_cast<uint32_t>(lw.shared_w2.cols);
                s.row_off  = 0u;
                s.col_off  = 0u;
                sources.push_back(s);
            }

            // 5. idx_wq_b: [4096, 1280] on the 8 index source layers (M = 1..48 with ALL_DENSE)
            if (is_idx_layer(L) && lw.idx_wq_b.valid() &&
                lw.idx_wq_b.rows == idx_out_dim && lw.idx_wq_b.cols == q_lora_rank) {
                InitSource s{};
                s.layer_id = L;
                s.kind     = Z2bMatrixKind::IdxWqB;
                s.d_weight = lw.idx_wq_b.weight;
                s.d_scale  = lw.idx_wq_b.scale;
                s.N        = static_cast<uint32_t>(idx_out_dim);
                s.K        = static_cast<uint32_t>(q_lora_rank);
                s.src_cols = static_cast<uint32_t>(q_lora_rank);
                s.row_off  = 0u;
                s.col_off  = 0u;
                sources.push_back(s);
            }
        }
        const bool main_ok = init_from_sources(sources, end_l, R, stream, zcfg);
        if (zcfg.dspark_enabled && weights.has_dspark()) {
            (void)init_dspark_from_runtime_weights(weights, H, q_lora_rank, stream, zcfg);
        }
        return main_ok || dspark_active_;
    }

    // Pass 27C: Encode & GPU-verify DSpark 3-layer dense projections (`wq_b`, `wo_a`, `wo_b`, `shared_w2`).
    // Independent fail-closed RAM check; never disrupts main-model Z2B if skipped/OOM!
    bool init_dspark_from_sources(
        const std::vector<InitSource>& sources,
        int num_dspark_layers,
        int rank,
        cudaStream_t stream,
        const Z2bRuntimeConfig& cfg = Z2bRuntimeConfig::from_env()
    ) noexcept {
        destroy_dspark();
        if (!cfg.enabled || !cfg.dspark_enabled || sources.empty() || num_dspark_layers <= 0) {
            return false;
        }
        size_t est_raw = 0u, max_w = 0u, max_s = 0u;
        bool any_strided = false, any_woa = false;
        for (const auto& src : sources) {
            if (!source_eligible(src, /*all_dense=*/true)) continue;
            const size_t wb = static_cast<size_t>(src.N) * src.K;
            const size_t sb = raw_scale_byte_count(src.N, src.K, ScaleMode::Block32x32Raw8);
            est_raw += wb + sb;
            if (wb > max_w) max_w = wb;
            if (sb > max_s) max_s = sb;
            if (src.col_off != 0u || src.src_cols != src.K) any_strided = true;
            if (src.kind == Z2bMatrixKind::WoA) any_woa = true;
        }
        if (est_raw == 0u) return false;

        const uint64_t avail_mib = read_mem_available_mib();
        const size_t est_bytes = (est_raw * 92u) / 100u + (16ULL << 20);
        const uint64_t need_mib = (est_bytes + (1ULL << 20) - 1ULL) >> 20;
        if (!ram_budget_allows(avail_mib, need_mib, cfg.min_free_ram_mib, cfg.headroom_mib)) {
            std::fprintf(stderr,
                         "[ds41_z2b_dspark] rank=%d WARNING: skipped, drafts are slower on every rank (MemAvailable=%llu MiB < floor=%llu + need=%llu + margin=%llu MiB); using raw FP8\n",
                         rank,
                         static_cast<unsigned long long>(avail_mib),
                         static_cast<unsigned long long>(cfg.min_free_ram_mib),
                         static_cast<unsigned long long>(need_mib),
                         static_cast<unsigned long long>(cfg.headroom_mib));
            return false;
        }

        uint32_t* d_err_cnt = nullptr;
        uint8_t*  d_tmp_w   = nullptr;
        uint8_t*  d_tmp_s   = nullptr;
        auto cleanup_tmp = [&]() noexcept {
            if (d_tmp_s)   { cudaFree(d_tmp_s);   d_tmp_s   = nullptr; }
            if (d_tmp_w)   { cudaFree(d_tmp_w);   d_tmp_w   = nullptr; }
            if (d_err_cnt) { cudaFree(d_err_cnt); d_err_cnt = nullptr; }
        };
        auto fail_dspark = [&]() noexcept -> bool {
            std::fprintf(stderr, "[ds41_z2b_dspark] rank=%d FAIL-CLOSED (memory, copy or check failed; CUDA says: %s); falling back to raw FP8\n",
                         rank, cudaGetErrorString(cudaPeekAtLastError()));
            (void)cudaGetLastError();
            cleanup_tmp();
            destroy_dspark();
            return false;
        };

        if (cudaMalloc(&d_err_cnt, sizeof(uint32_t)) != cudaSuccess) return fail_dspark();
        if (any_strided) {
            if (cudaMalloc(&d_tmp_w, max_w) != cudaSuccess ||
                cudaMalloc(&d_tmp_s, max_s) != cudaSuccess) {
                return fail_dspark();
            }
        }
        if (any_woa && (!d_woa_scratch_bf16_ || !d_woa_blk_ctr_)) {
            const size_t scr_bytes = static_cast<size_t>(kWoaScratchMaxM) * kWoaScratchMaxN * sizeof(__nv_bfloat16);
            const size_t ctr_bytes = static_cast<size_t>(kWoaScratchMaxBlks) * sizeof(uint32_t);
            if (cudaMalloc(&d_woa_scratch_bf16_, scr_bytes) != cudaSuccess ||
                cudaMalloc(&d_woa_blk_ctr_, ctr_bytes) != cudaSuccess ||
                cudaMemsetAsync(d_woa_blk_ctr_, 0, ctr_bytes, stream) != cudaSuccess) {
                return fail_dspark();
            }
        }

        std::vector<uint8_t> h_w, h_s;
        try {
            h_w.resize(max_w);
            h_s.resize(max_s);
            dspark_layers_.resize(static_cast<size_t>(num_dspark_layers));
        } catch (...) {
            return fail_dspark();
        }

        Z2bEncodeOptions enc_opts{};
        enc_opts.threads               = cfg.encode_threads;
        enc_opts.max_size_ratio        = cfg.max_size_ratio;
        enc_opts.weft_interleave       = true;
        enc_opts.allow_delta4_scales   = false;
        enc_opts.verify_host_roundtrip = false;

        uint32_t n_wqb = 0u, n_woa = 0u, n_wob = 0u, n_sh2 = 0u;
        for (const auto& src : sources) {
            if (src.layer_id < 0 || src.layer_id >= num_dspark_layers) continue;
            if (!source_eligible(src, /*all_dense=*/true)) continue;

            const size_t wb = static_cast<size_t>(src.N) * src.K;
            const size_t sb = raw_scale_byte_count(src.N, src.K, ScaleMode::Block32x32Raw8);
            const uint32_t kb_src = src.src_cols >> 5u;
            const uint8_t* d_src_w = src.d_weight + static_cast<size_t>(src.row_off) * src.src_cols;
            const uint8_t* d_src_s = src.d_scale  + static_cast<size_t>(src.row_off >> 5u) * kb_src;
            const bool is_strided  = (src.col_off != 0u) || (src.src_cols != src.K);

            cudaError_t st = cudaSuccess;
            if (!is_strided) {
                st = cudaMemcpyAsync(h_w.data(), d_src_w, wb, cudaMemcpyDeviceToHost, stream);
                if (st == cudaSuccess) st = cudaMemcpyAsync(h_s.data(), d_src_s, sb, cudaMemcpyDeviceToHost, stream);
            } else {
                const uint32_t kb_dst = src.K >> 5u;
                const uint32_t kb_off = src.col_off >> 5u;
                st = cudaMemcpy2DAsync(h_w.data(), src.K, d_src_w + src.col_off, src.src_cols,
                                       src.K, src.N, cudaMemcpyDeviceToHost, stream);
                if (st == cudaSuccess) {
                    st = cudaMemcpy2DAsync(h_s.data(), kb_dst, d_src_s + kb_off, kb_src,
                                           kb_dst, src.N >> 5u, cudaMemcpyDeviceToHost, stream);
                }
            }
            if (st == cudaSuccess) st = cudaStreamSynchronize(stream);
            if (st != cudaSuccess) return fail_dspark();

            Z2bBlob blob;
            if (!encode_mxfp8(h_w.data(), h_s.data(), src.N, src.K, ScaleMode::Block32x32Raw8, enc_opts, blob)) {
                return fail_dspark();
            }
            if (!blob.compressed) continue;

            MatrixSlot slot{};
            slot.row_off = src.row_off;
            slot.col_off = src.col_off;
            st = upload_z2b_tensor(blob, slot.dev);
            if (st != cudaSuccess) { free_z2b_tensor(slot.dev); return fail_dspark(); }

            const uint8_t* d_ref_w = d_src_w;
            const uint8_t* d_ref_s = d_src_s;
            if (is_strided) {
                const uint32_t kb_dst = src.K >> 5u;
                const uint32_t kb_off = src.col_off >> 5u;
                st = cudaMemcpy2DAsync(d_tmp_w, src.K, d_src_w + src.col_off, src.src_cols,
                                       src.K, src.N, cudaMemcpyDeviceToDevice, stream);
                if (st == cudaSuccess) {
                    st = cudaMemcpy2DAsync(d_tmp_s, kb_dst, d_src_s + kb_off, kb_src,
                                           kb_dst, src.N >> 5u, cudaMemcpyDeviceToDevice, stream);
                }
                if (st != cudaSuccess) { free_z2b_tensor(slot.dev); return fail_dspark(); }
                d_ref_w = d_tmp_w;
                d_ref_s = d_tmp_s;
            }

            uint32_t vfy_errs = 0xFFFFFFFFu;
            st = verify_z2b_roundtrip_gpu(slot.dev.view, d_ref_w, d_ref_s, stream, &vfy_errs, d_err_cnt);
            if (st != cudaSuccess || vfy_errs != 0u) {
                free_z2b_tensor(slot.dev);
                return fail_dspark();
            }

            LayerSlots& ls = dspark_layers_[static_cast<size_t>(src.layer_id)];
            switch (src.kind) {
                case Z2bMatrixKind::WqB:      free_z2b_tensor(ls.wq_b.dev);      ls.wq_b      = slot; ++n_wqb; break;
                case Z2bMatrixKind::WoA:      free_z2b_tensor(ls.wo_a.dev);      ls.wo_a      = slot; ++n_woa; break;
                case Z2bMatrixKind::WoB:      free_z2b_tensor(ls.wo_b.dev);      ls.wo_b      = slot; ++n_wob; break;
                case Z2bMatrixKind::SharedW2: free_z2b_tensor(ls.shared_w2.dev); ls.shared_w2 = slot; ++n_sh2; break;
                default: free_z2b_tensor(slot.dev); continue;
            }
            stats_.dspark_raw_bytes += blob.stats.raw_total_bytes;
            stats_.dspark_z2b_bytes += slot.dev.bytes;
            stats_.encoded_dspark_total++;
        }

        cleanup_tmp();
        if (stats_.encoded_dspark_total == 0u) {
            destroy_dspark();
            return false;
        }
        prewarm_kernel_attributes();
        dspark_active_ = true;
        if (rank == 0) {
            const double raw_mb = static_cast<double>(stats_.dspark_raw_bytes) / (1024.0 * 1024.0);
            const double z2b_mb = static_cast<double>(stats_.dspark_z2b_bytes) / (1024.0 * 1024.0);
            std::fprintf(stderr,
                         "[ds41_z2b_dspark] rank=0 ACTIVE (0-ULP verified): wq_b=%u wo_a=%u wo_b=%u shared_w2=%u | %.1f MiB -> %.1f MiB (saved %.1f MiB)\n",
                         n_wqb, n_woa, n_wob, n_sh2, raw_mb, z2b_mb, raw_mb - z2b_mb);
        }
        return true;
    }

    template <class WeightsT>
    bool init_dspark_from_runtime_weights(
        const WeightsT& weights,
        int H,
        int q_lora_rank,
        cudaStream_t stream,
        const Z2bRuntimeConfig& zcfg = Z2bRuntimeConfig::from_env()
    ) noexcept {
        if (!zcfg.enabled || !zcfg.dspark_enabled || !weights.has_dspark()) return false;
        const auto& dsp   = weights.dspark();
        const int R       = weights.rank();
        const int W       = std::max(1, weights.world_size());
        const auto shard  = ds41::tp::attn_shard(R, W);
        const int wqb_n   = shard.q_rows;
        const int woa_n   = shard.o_mid;

        std::vector<InitSource> sources;
        sources.reserve(static_cast<size_t>(dsp.num_layers) * 4u);
        for (int m = 0; m < dsp.num_layers; ++m) {
            const auto& lw = dsp.layers[static_cast<size_t>(m)];
            if (lw.wq_b.valid() && lw.wq_b.cols == q_lora_rank && wqb_n > 0) {
                const int wqb_row_off = shard.wq_b_off(lw.attn_sharded_in_pack);
                if (wqb_row_off >= 0 && wqb_row_off + wqb_n <= lw.wq_b.rows) {
                    InitSource s{};
                    s.layer_id = m; s.kind = Z2bMatrixKind::WqB;
                    s.d_weight = lw.wq_b.weight; s.d_scale = lw.wq_b.scale;
                    s.N = static_cast<uint32_t>(wqb_n); s.K = static_cast<uint32_t>(q_lora_rank);
                    s.src_cols = static_cast<uint32_t>(lw.wq_b.cols);
                    s.row_off = static_cast<uint32_t>(wqb_row_off); s.col_off = 0u;
                    sources.push_back(s);
                }
            }
            if (lw.wo_a.valid() && lw.wo_a.cols == 4096 && woa_n > 0 &&
                static_cast<uint32_t>(woa_n) <= kWoaScratchMaxN) {
                const int woa_row_off = shard.wo_a_off(lw.attn_sharded_in_pack);
                if (woa_row_off >= 0 && woa_row_off + woa_n <= lw.wo_a.rows) {
                    InitSource s{};
                    s.layer_id = m; s.kind = Z2bMatrixKind::WoA;
                    s.d_weight = lw.wo_a.weight; s.d_scale = lw.wo_a.scale;
                    s.N = static_cast<uint32_t>(woa_n); s.K = 4096u; s.src_cols = 4096u;
                    s.row_off = static_cast<uint32_t>(woa_row_off); s.col_off = 0u;
                    sources.push_back(s);
                }
            }
            if (lw.wo_b.valid() && lw.wo_b.rows == H && shard.has_wo_b(lw.wo_b.cols)) {
                InitSource s{};
                s.layer_id = m; s.kind = Z2bMatrixKind::WoB;
                s.d_weight = lw.wo_b.weight; s.d_scale = lw.wo_b.scale;
                s.N = static_cast<uint32_t>(H); s.K = static_cast<uint32_t>(shard.o_mid);
                s.src_cols = static_cast<uint32_t>(lw.wo_b.cols);
                s.row_off = 0u; s.col_off = static_cast<uint32_t>(shard.wo_b_col_off(lw.wo_b.cols));
                sources.push_back(s);
            }
            const bool run_shared = (!lw.shared_replicated) || (R == 0);
            if (run_shared && lw.shared_w2.valid() && lw.shared_w2.rows == H &&
                lw.shared_w1.valid() && lw.shared_w2.cols == lw.shared_w1.rows) {
                InitSource s{};
                s.layer_id = m; s.kind = Z2bMatrixKind::SharedW2;
                s.d_weight = lw.shared_w2.weight; s.d_scale = lw.shared_w2.scale;
                s.N = static_cast<uint32_t>(H); s.K = static_cast<uint32_t>(lw.shared_w2.cols);
                s.src_cols = static_cast<uint32_t>(lw.shared_w2.cols);
                s.row_off = 0u; s.col_off = 0u;
                sources.push_back(s);
            }
        }
        return init_dspark_from_sources(sources, dsp.num_layers, R, stream, zcfg);
    }

    bool try_launch_wo_b(
        int layer_id,
        const uint8_t* mid_fp8, const uint8_t* mid_sc,
        float* out_f32,
        int M, int N, int K, int w_col_off,
        bool enable_pdl,
        cudaStream_t stream,
        ds41::wormhole::WormholeEpilogueSink wh_sink = {}
    ) const noexcept {
        if (!active_ || layer_id < 0 || static_cast<size_t>(layer_id) >= layers_.size()) return false;
        if (M <= 0 || N <= 0 || K <= 0 || w_col_off < 0) return false;
        if (!should_dispatch_decode(Z2bMatrixKind::WoB,
                                    static_cast<uint32_t>(M),
                                    static_cast<uint32_t>(N),
                                    static_cast<uint32_t>(K),
                                    all_dense_active_, selective_active_)) {
            return false;
        }
        const MatrixSlot& slot = layers_[static_cast<size_t>(layer_id)].wo_b;
        if (!slot.valid() ||
            slot.dev.hdr.N != static_cast<uint32_t>(N) ||
            slot.dev.hdr.K != static_cast<uint32_t>(K) ||
            slot.col_off   != static_cast<uint32_t>(w_col_off)) {
            return false;
        }
        Z2bDecodeLaunchConfig cfg{};
        cfg.out_bf16   = false;
        cfg.enable_pdl = enable_pdl && (M <= 16);
        cfg.groups     = 1u;
        cfg.wh_sink    = wh_sink;
        return launch_linear_z2b_mxfp8_decode(
                   mid_fp8, mid_sc, slot.dev.view, out_f32, static_cast<uint32_t>(M), cfg, stream) == cudaSuccess;
    }

    bool wq_b_prefetch_span(int layer_id, int M, int N, int K, int w_row_off,
                            const void*& out_ptr, size_t& out_bytes) const noexcept {
        if (!active_ || !all_dense_active_ || layer_id < 0 || static_cast<size_t>(layer_id) >= layers_.size()) return false;
        if (M <= 0 || N <= 0 || K <= 0 || w_row_off < 0) return false;
        if (!should_dispatch_decode(Z2bMatrixKind::WqB,
                                    static_cast<uint32_t>(M),
                                    static_cast<uint32_t>(N),
                                    static_cast<uint32_t>(K),
                                    all_dense_active_, selective_active_)) {
            return false;
        }
        const MatrixSlot& slot = layers_[static_cast<size_t>(layer_id)].wq_b;
        if (!slot.valid() ||
            slot.dev.hdr.N != static_cast<uint32_t>(N) ||
            slot.dev.hdr.K != static_cast<uint32_t>(K) ||
            slot.row_off   != static_cast<uint32_t>(w_row_off)) {
            return false;
        }
        out_ptr   = slot.dev.d_blob;
        out_bytes = slot.dev.bytes;
        return true;
    }

    // Pass 20B: Expose contiguous Z2B device spans for `wo_a` and `wo_b` so
    // Attention-Window L2 Prefetch warms the exact Z2B bytes read immediately after FlashAttention.
    bool wo_a_prefetch_span(int layer_id, int M, int o_rank, int k_per_grp, int o_grp, int w_row_off,
                            const void*& out_ptr, size_t& out_bytes) const noexcept {
        if (!active_ || !all_dense_active_ || layer_id < 0 || static_cast<size_t>(layer_id) >= layers_.size()) return false;
        if (M <= 0 || M > static_cast<int>(kWoaScratchMaxM) || o_rank <= 0 || k_per_grp <= 0 || o_grp <= 0 || w_row_off < 0) return false;
        const uint32_t N_tot = static_cast<uint32_t>(o_rank) * static_cast<uint32_t>(o_grp);
        if (N_tot > kWoaScratchMaxN) return false;
        if (!should_dispatch_decode(Z2bMatrixKind::WoA,
                                    static_cast<uint32_t>(M),
                                    N_tot,
                                    static_cast<uint32_t>(k_per_grp),
                                    all_dense_active_, selective_active_)) {
            return false;
        }
        const MatrixSlot& slot = layers_[static_cast<size_t>(layer_id)].wo_a;
        if (!slot.valid() ||
            slot.dev.hdr.N != N_tot ||
            slot.dev.hdr.K != static_cast<uint32_t>(k_per_grp) ||
            slot.row_off   != static_cast<uint32_t>(w_row_off)) {
            return false;
        }
        out_ptr   = slot.dev.d_blob;
        out_bytes = slot.dev.bytes;
        return true;
    }

    bool wo_b_prefetch_span(int layer_id, int M, int N, int K, int w_col_off,
                            const void*& out_ptr, size_t& out_bytes) const noexcept {
        if (!active_ || layer_id < 0 || static_cast<size_t>(layer_id) >= layers_.size()) return false;
        if (M <= 0 || N <= 0 || K <= 0 || w_col_off < 0) return false;
        if (!should_dispatch_decode(Z2bMatrixKind::WoB,
                                    static_cast<uint32_t>(M),
                                    static_cast<uint32_t>(N),
                                    static_cast<uint32_t>(K),
                                    all_dense_active_, selective_active_)) {
            return false;
        }
        const MatrixSlot& slot = layers_[static_cast<size_t>(layer_id)].wo_b;
        if (!slot.valid() ||
            slot.dev.hdr.N != static_cast<uint32_t>(N) ||
            slot.dev.hdr.K != static_cast<uint32_t>(K) ||
            slot.col_off   != static_cast<uint32_t>(w_col_off)) {
            return false;
        }
        out_ptr   = slot.dev.d_blob;
        out_bytes = slot.dev.bytes;
        return true;
    }

    bool try_launch_wq_b_rope(
        int layer_id,
        const uint8_t* qr_fp8, const uint8_t* qr_sc,
        __nv_bfloat16* q_out,
        int M, int N, int K, int w_row_off,
        const int32_t* positions, const float* freqs32,
        bool enable_pdl, bool tide_m8,
        cudaStream_t stream
    ) const noexcept {
        if (!active_ || !all_dense_active_ || layer_id < 0 || static_cast<size_t>(layer_id) >= layers_.size()) return false;
        if (M <= 0 || N <= 0 || K <= 0 || w_row_off < 0) return false;
        if (!should_dispatch_decode(Z2bMatrixKind::WqB,
                                    static_cast<uint32_t>(M),
                                    static_cast<uint32_t>(N),
                                    static_cast<uint32_t>(K),
                                    all_dense_active_, selective_active_)) {
            return false;
        }
        const MatrixSlot& slot = layers_[static_cast<size_t>(layer_id)].wq_b;
        if (!slot.valid() ||
            slot.dev.hdr.N != static_cast<uint32_t>(N) ||
            slot.dev.hdr.K != static_cast<uint32_t>(K) ||
            slot.row_off   != static_cast<uint32_t>(w_row_off)) {
            return false;
        }
        return launch_z2b_rope_bf16_decode<512>(
                   qr_fp8, qr_sc, slot.dev.view, q_out, static_cast<uint32_t>(M),
                   positions, freqs32, enable_pdl && (M <= 16), tide_m8, stream) == cudaSuccess;
    }

    bool try_launch_wo_a_fp8(
        int layer_id,
        const uint8_t* o_fp8, const uint8_t* o_sc,
        uint8_t* mid_fp8, uint8_t* mid_sc,
        int M, int o_rank, int k_per_grp, int o_grp, int w_row_off,
        bool enable_pdl,
        cudaStream_t stream
    ) const noexcept {
        if (!active_ || !all_dense_active_ || layer_id < 0 || static_cast<size_t>(layer_id) >= layers_.size()) return false;
        if (!d_woa_scratch_bf16_ || !d_woa_blk_ctr_) return false;
        if (M <= 0 || M > static_cast<int>(kWoaScratchMaxM) || o_rank <= 0 || k_per_grp <= 0 || o_grp <= 0 || w_row_off < 0) {
            return false;
        }
        const uint32_t N_tot = static_cast<uint32_t>(o_rank) * static_cast<uint32_t>(o_grp);
        if (N_tot > kWoaScratchMaxN) return false;
        if (!should_dispatch_decode(Z2bMatrixKind::WoA,
                                    static_cast<uint32_t>(M),
                                    N_tot,
                                    static_cast<uint32_t>(k_per_grp),
                                    all_dense_active_, selective_active_)) {
            return false;
        }
        const MatrixSlot& slot = layers_[static_cast<size_t>(layer_id)].wo_a;
        if (!slot.valid() ||
            slot.dev.hdr.N != N_tot ||
            slot.dev.hdr.K != static_cast<uint32_t>(k_per_grp) ||
            slot.row_off   != static_cast<uint32_t>(w_row_off)) {
            return false;
        }
        return launch_z2b_wo_a_fp8_decode(
                   o_fp8, o_sc, slot.dev.view, d_woa_scratch_bf16_, d_woa_blk_ctr_,
                   mid_fp8, mid_sc, static_cast<uint32_t>(M),
                   static_cast<uint32_t>(o_rank), static_cast<uint32_t>(o_grp),
                   enable_pdl && (M <= 16), stream) == cudaSuccess;
    }

    bool try_launch_shared_w2(
        int layer_id,
        const uint8_t* sh_fp8, const uint8_t* sh_sc,
        float* out_f32,
        int M, int N, int K,
        cudaStream_t stream,
        ds41::wormhole::WormholeEpilogueSink wh_sink = {},
        bool enable_pdl = false,
        bool tide_m8 = true,
        uint32_t* done_arrive_ctr = nullptr,
        uint32_t* done_flag = nullptr
    ) const noexcept {
        if (!active_ || layer_id < 0 || static_cast<size_t>(layer_id) >= layers_.size()) return false;
        if (M <= 0 || N <= 0 || K <= 0) return false;
        if (!should_dispatch_decode(Z2bMatrixKind::SharedW2,
                                    static_cast<uint32_t>(M),
                                    static_cast<uint32_t>(N),
                                    static_cast<uint32_t>(K),
                                    all_dense_active_, selective_active_)) {
            return false;
        }
        const MatrixSlot& slot = layers_[static_cast<size_t>(layer_id)].shared_w2;
        if (!slot.valid() ||
            slot.dev.hdr.N != static_cast<uint32_t>(N) ||
            slot.dev.hdr.K != static_cast<uint32_t>(K)) {
            return false;
        }
        // Pass 37D wide<576> consumes the verified WEFT blob directly (only
        // K=5120 needs midpoints). A regular stream launch waits for the full
        // producer. Keep the fused kernel for completion flags and transport.
        const bool needs_epilogue = done_arrive_ctr || done_flag || wh_sink.ring_ctrl ||
                                    wh_sink.ring_ds || wh_sink.wave_sync || wh_sink.direct_mr_1wave;
        if (use_p37d_shared_w2(p37d_shared_w2_, M, N, K, needs_epilogue)) {
            const auto status = ds41::p37d::launch_dense<false>(
                sh_fp8, sh_sc, slot.dev.view, out_f32, static_cast<unsigned>(M), stream);
            if (status != cudaErrorInvalidValue) return status == cudaSuccess;
        }
        return launch_z2b_shared_w2_decode(
                   sh_fp8, sh_sc, slot.dev.view, out_f32, static_cast<uint32_t>(M),
                   enable_pdl && (M <= 16), tide_m8, done_arrive_ctr, done_flag, wh_sink, stream) == cudaSuccess;
    }

    bool try_launch_idx_wq_b(
        int layer_id,
        const uint8_t* qr_fp8, const uint8_t* qr_sc,
        __nv_bfloat16* idx_q_out,
        int M, int N, int K,
        cudaStream_t stream
    ) const noexcept {
        if (!active_ || layer_id < 0 || static_cast<size_t>(layer_id) >= layers_.size()) return false;
        if (M <= 0 || N <= 0 || K <= 0) return false;
        // Unfused idx_wq_b path (M = 33..48 fallback)
        if (M < 33 || M > 48) return false;
        if (!should_dispatch_decode(Z2bMatrixKind::IdxWqB,
                                    static_cast<uint32_t>(M),
                                    static_cast<uint32_t>(N),
                                    static_cast<uint32_t>(K),
                                    all_dense_active_, selective_active_)) {
            return false;
        }
        const MatrixSlot& slot = layers_[static_cast<size_t>(layer_id)].idx_wq_b;
        if (!slot.valid() ||
            slot.dev.hdr.N != static_cast<uint32_t>(N) ||
            slot.dev.hdr.K != static_cast<uint32_t>(K)) {
            return false;
        }
        Z2bDecodeLaunchConfig cfg{};
        cfg.out_bf16   = true;
        cfg.enable_pdl = false;
        cfg.groups     = 1u;
        return launch_linear_z2b_mxfp8_decode(
                   qr_fp8, qr_sc, slot.dev.view, idx_q_out, static_cast<uint32_t>(M), cfg, stream) == cudaSuccess;
    }

    bool try_launch_idx_wq_b_rope(
        int layer_id,
        const uint8_t* qr_fp8, const uint8_t* qr_sc,
        __nv_bfloat16* idx_q_out,
        int M, int N, int K,
        const int32_t* positions, const float* freqs32,
        bool enable_pdl, bool tide_m8,
        cudaStream_t stream
    ) const noexcept {
        if (!active_ || !all_dense_active_ || layer_id < 0 || static_cast<size_t>(layer_id) >= layers_.size()) return false;
        if (M <= 0 || N <= 0 || K <= 0) return false;
        if (!should_dispatch_decode(Z2bMatrixKind::IdxWqB,
                                    static_cast<uint32_t>(M),
                                    static_cast<uint32_t>(N),
                                    static_cast<uint32_t>(K),
                                    all_dense_active_, selective_active_)) {
            return false;
        }
        const MatrixSlot& slot = layers_[static_cast<size_t>(layer_id)].idx_wq_b;
        if (!slot.valid() ||
            slot.dev.hdr.N != static_cast<uint32_t>(N) ||
            slot.dev.hdr.K != static_cast<uint32_t>(K)) {
            return false;
        }
        return launch_z2b_rope_bf16_decode<128>(
                   qr_fp8, qr_sc, slot.dev.view, idx_q_out, static_cast<uint32_t>(M),
                   positions, freqs32, enable_pdl && (M <= 16), tide_m8, stream) == cudaSuccess;
    }

    bool try_launch_rides_idx_wqb_plus_iw(
        int layer_id,
        const uint8_t* qr_fp8, const uint8_t* qr_sc,
        __nv_bfloat16* idx_q_out,
        const int32_t* positions, const float* freqs32,
        const __nv_bfloat16* x_in, const __nv_bfloat16* w_iw,
        float* iw_out, float iw_scale,
        int M, int N, int K,
        bool enable_pdl,
        cudaStream_t stream
    ) const noexcept {
        if (!active_ || !all_dense_active_ || layer_id < 0 || static_cast<size_t>(layer_id) >= layers_.size()) return false;
        if (M <= 0 || M > 16 || N != 4096 || K <= 0) return false;
        const MatrixSlot& slot = layers_[static_cast<size_t>(layer_id)].idx_wq_b;
        if (!slot.valid() ||
            slot.dev.hdr.N != static_cast<uint32_t>(N) ||
            slot.dev.hdr.K != static_cast<uint32_t>(K)) {
            return false;
        }
        return launch_z2b_rides_idx_wqb_plus_iw(
                   qr_fp8, qr_sc, slot.dev.view, idx_q_out, positions, freqs32,
                   x_in, w_iw, iw_out, iw_scale, static_cast<uint32_t>(M), enable_pdl, stream) == cudaSuccess;
    }

    // ---- Pass 27C: DSpark 3-Layer 0-ULP Z2B-MXFP8 Launchers ----
    bool try_launch_dspark_wq_b_rope(
        int mtp_idx,
        const uint8_t* qr_fp8, const uint8_t* qr_sc,
        __nv_bfloat16* q_out,
        int M, int N, int K, int w_row_off,
        const int32_t* positions, const float* freqs32,
        bool enable_pdl, bool tide_m8,
        cudaStream_t stream
    ) const noexcept {
        if (!dspark_active_ || mtp_idx < 0 || static_cast<size_t>(mtp_idx) >= dspark_layers_.size()) return false;
        if (M <= 0 || N <= 0 || K <= 0 || w_row_off < 0) return false;
        if (!should_dispatch_decode(Z2bMatrixKind::WqB, static_cast<uint32_t>(M),
                                    static_cast<uint32_t>(N), static_cast<uint32_t>(K), true)) return false;
        const MatrixSlot& slot = dspark_layers_[static_cast<size_t>(mtp_idx)].wq_b;
        if (!slot.valid() || slot.dev.hdr.N != static_cast<uint32_t>(N) ||
            slot.dev.hdr.K != static_cast<uint32_t>(K) || slot.row_off != static_cast<uint32_t>(w_row_off)) {
            return false;
        }
        return launch_z2b_rope_bf16_decode<512>(
                   qr_fp8, qr_sc, slot.dev.view, q_out, static_cast<uint32_t>(M),
                   positions, freqs32, enable_pdl && (M <= 16), tide_m8, stream) == cudaSuccess;
    }

    bool try_launch_dspark_wo_a_fp8(
        int mtp_idx,
        const uint8_t* o_fp8, const uint8_t* o_sc,
        uint8_t* mid_fp8, uint8_t* mid_sc,
        int M, int o_rank, int k_per_grp, int o_grp, int w_row_off,
        bool enable_pdl,
        cudaStream_t stream
    ) const noexcept {
        if (!dspark_active_ || mtp_idx < 0 || static_cast<size_t>(mtp_idx) >= dspark_layers_.size()) return false;
        if (!d_woa_scratch_bf16_ || !d_woa_blk_ctr_) return false;
        if (M <= 0 || M > static_cast<int>(kWoaScratchMaxM) || o_rank <= 0 || k_per_grp <= 0 || o_grp <= 0 || w_row_off < 0) {
            return false;
        }
        const uint32_t N_tot = static_cast<uint32_t>(o_rank) * static_cast<uint32_t>(o_grp);
        if (N_tot > kWoaScratchMaxN) return false;
        if (!should_dispatch_decode(Z2bMatrixKind::WoA, static_cast<uint32_t>(M),
                                    N_tot, static_cast<uint32_t>(k_per_grp), true)) return false;
        const MatrixSlot& slot = dspark_layers_[static_cast<size_t>(mtp_idx)].wo_a;
        if (!slot.valid() || slot.dev.hdr.N != N_tot ||
            slot.dev.hdr.K != static_cast<uint32_t>(k_per_grp) || slot.row_off != static_cast<uint32_t>(w_row_off)) {
            return false;
        }
        return launch_z2b_wo_a_fp8_decode(
                   o_fp8, o_sc, slot.dev.view, d_woa_scratch_bf16_, d_woa_blk_ctr_,
                   mid_fp8, mid_sc, static_cast<uint32_t>(M),
                   static_cast<uint32_t>(o_rank), static_cast<uint32_t>(o_grp),
                   enable_pdl && (M <= 16), stream) == cudaSuccess;
    }

    bool try_launch_dspark_wo_b(
        int mtp_idx,
        const uint8_t* mid_fp8, const uint8_t* mid_sc,
        float* out_f32,
        int M, int N, int K, int w_col_off,
        bool enable_pdl,
        cudaStream_t stream,
        ds41::wormhole::WormholeEpilogueSink wh_sink = {}
    ) const noexcept {
        if (!dspark_active_ || mtp_idx < 0 || static_cast<size_t>(mtp_idx) >= dspark_layers_.size()) return false;
        if (M <= 0 || N <= 0 || K <= 0 || w_col_off < 0) return false;
        if (!should_dispatch_decode(Z2bMatrixKind::WoB, static_cast<uint32_t>(M),
                                    static_cast<uint32_t>(N), static_cast<uint32_t>(K), true)) return false;
        const MatrixSlot& slot = dspark_layers_[static_cast<size_t>(mtp_idx)].wo_b;
        if (!slot.valid() || slot.dev.hdr.N != static_cast<uint32_t>(N) ||
            slot.dev.hdr.K != static_cast<uint32_t>(K) || slot.col_off != static_cast<uint32_t>(w_col_off)) {
            return false;
        }
        Z2bDecodeLaunchConfig cfg{};
        cfg.out_bf16   = false;
        cfg.enable_pdl = enable_pdl && (M <= 16);
        cfg.groups     = 1u;
        cfg.wh_sink    = wh_sink;
        return launch_linear_z2b_mxfp8_decode(
                   mid_fp8, mid_sc, slot.dev.view, out_f32, static_cast<uint32_t>(M), cfg, stream) == cudaSuccess;
    }

    bool has_dspark_shared_w2(int mtp_idx, int M, int N, int K) const noexcept {
        if (!dspark_active_ || mtp_idx < 0 || static_cast<size_t>(mtp_idx) >= dspark_layers_.size()) return false;
        if (M <= 0 || N <= 0 || K <= 0) return false;
        if (!should_dispatch_decode(Z2bMatrixKind::SharedW2, static_cast<uint32_t>(M),
                                    static_cast<uint32_t>(N), static_cast<uint32_t>(K), true)) return false;
        const MatrixSlot& slot = dspark_layers_[static_cast<size_t>(mtp_idx)].shared_w2;
        return slot.valid() && slot.dev.hdr.N == static_cast<uint32_t>(N) &&
               slot.dev.hdr.K == static_cast<uint32_t>(K);
    }

    bool try_launch_dspark_shared_w2(
        int mtp_idx,
        const uint8_t* sh_fp8, const uint8_t* sh_sc,
        float* out_f32,
        int M, int N, int K,
        cudaStream_t stream,
        bool enable_pdl = false,
        bool tide_m8 = true
    ) const noexcept {
        if (!has_dspark_shared_w2(mtp_idx, M, N, K)) return false;
        const MatrixSlot& slot = dspark_layers_[static_cast<size_t>(mtp_idx)].shared_w2;
        return launch_z2b_shared_w2_decode(
                   sh_fp8, sh_sc, slot.dev.view, out_f32, static_cast<uint32_t>(M),
                   enable_pdl && (M <= 16), tide_m8, nullptr, nullptr, {}, stream) == cudaSuccess;
    }

private:
    std::vector<LayerSlots> layers_;
    std::vector<LayerSlots> dspark_layers_;
    __nv_bfloat16*          d_woa_scratch_bf16_ = nullptr;
    uint32_t*               d_woa_blk_ctr_      = nullptr;
    bool                    active_             = false;
    bool                    all_dense_active_   = false;
    bool                    selective_active_   = false;
    bool                    p37d_shared_w2_     = false;
    bool                    dspark_active_      = false;
    Z2bBridgeStats          stats_{};
};

#endif  // defined(__CUDACC__)

}  // namespace ds41::z2b
