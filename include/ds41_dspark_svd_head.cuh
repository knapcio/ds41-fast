#pragma once

// ============================================================================
// include/ds41_dspark_svd_head.cuh — Pass 15S: L2-Resident Rank-256 INT8 SVD
//   Drafter Proposal Head (+ Optional Exact Top-K In-Place Rescore)
//
// Strictly lossless target output (TVD = 0.0 / 0-ULP):
//   - Used ONLY inside the DSpark drafter (`draft_dspark_block`); the target
//     model verifier always runs exact `Cert-INT8` / `BF16` LM head.
//   - Replaces the 165.5 MB/rank full INT8 LM head read from LPDDR5X (~0.75 ms)
//     with an 11.0 MB/rank L2-resident Rank-256 INT8 SVD factorization loaded
//     from `ds41_dspark_svd256.bin` (format `DS41SVD2`, exported by
//     `pack/export_aux_tables_1214.py --svd`):
//       * Vt      [R=256, H=5120] FP16  = 2.62 MB (L2::evict_last)
//       * U_q     [V_local=32320, R=256] INT8 = 8.27 MB (L2::evict_last)
//       * U_scale [V_local=32320] FP32  = 0.13 MB
//     Total = 11.02 MB (< 50% of GB10's 24 MiB L2 cache!).
//   - 3-stage 100% CUDA-Graph-capturable pipeline:
//       1. Project X [M, H] BF16 x Vt^T [H, R] FP16 -> Z [M, R] -> quantize to
//          Z_q [M, R] INT8 + Z_scale [M] FP32 (reads Vt ONCE across all M).
//       2. Screen Z_q [M, R] INT8 x U_q^T [R, V_local] INT8 -> Y [M, V_local]
//          (M <= 8: multi-M __dp4a reading U_q ONCE with Z_q in SMEM;
//           M >= 9: Blackwell native INT8 TC `mma.m16n8k32.s32.s8.s8.s32`!).
//       3. Optional exact in-place Top-K_cand rescore (`rescore_k` in
//          {0, 128, 256, 512}): coalesced strided 32-CTA Top-K extraction +
//          exact INT8 (or BF16) dot-product overwrite of the shortlisted
//          entries in `Y[m, vid]` -> preserves full 32K approx logits for
//          Markov-256 while restoring near-100% Top-1/Top-2 fidelity!
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include "ds41_dspark_int8_head.cuh"
#endif

namespace ds41::runtime::dspark_svd {

// Exact 128-byte binary header matching `pack/export_aux_tables_1214.py` (`DS41SVD2`, `<8sIIIIIQQQQ32s36s`)
#pragma pack(push, 1)
struct Svd256FileHeader {
    char     magic[8];        // "DS41SVD2"
    uint32_t version;         // 1
    uint32_t vocab_size;      // 129280
    uint32_t hidden_size;     // 5120
    uint32_t rank_svd;        // 256
    uint32_t world_size;      // 4
    uint64_t vt_offset;       // byte offset of Vt [R, H] FP16
    uint64_t uq_offset;       // byte offset of U_q [V_total, R] INT8
    uint64_t uscale_offset;   // byte offset of U_scale [V_total] FP32
    uint64_t total_bytes;     // total aligned file length
    uint8_t  payload_sha[32]; // SHA-256 of (vt_bytes || uq_bytes || uscale_bytes)
    uint8_t  reserved[36];
};
#pragma pack(pop)
static_assert(sizeof(Svd256FileHeader) == 128, "Svd256FileHeader must be 128 bytes");

inline bool validate_svd256_header(
    const Svd256FileHeader& hdr,
    int expected_hidden,
    int local_vocab_offset,
    int local_vocab_rows,
    uint64_t file_size_bytes = 0ULL
) noexcept {
    if (std::memcmp(hdr.magic, "DS41SVD2", 8) != 0) return false;
    if (hdr.version != 1u) return false;
    if (expected_hidden > 0 && static_cast<int>(hdr.hidden_size) != expected_hidden) return false;
    if (hdr.hidden_size == 0u || (hdr.hidden_size & 31u) != 0u) return false;
    if (hdr.rank_svd == 0u || (hdr.rank_svd & 31u) != 0u || hdr.rank_svd > 1024u) return false;
    if (hdr.vocab_size == 0u) return false;
    if (local_vocab_offset < 0 || local_vocab_rows <= 0) return false;
    if (static_cast<uint64_t>(local_vocab_offset) + static_cast<uint64_t>(local_vocab_rows) >
        static_cast<uint64_t>(hdr.vocab_size)) {
        return false;
    }
    const uint64_t vt_bytes  = static_cast<uint64_t>(hdr.rank_svd) * static_cast<uint64_t>(hdr.hidden_size) * 2ULL;
    const uint64_t uq_bytes  = static_cast<uint64_t>(hdr.vocab_size) * static_cast<uint64_t>(hdr.rank_svd);
    const uint64_t usc_bytes = static_cast<uint64_t>(hdr.vocab_size) * 4ULL;
    if (hdr.vt_offset < sizeof(Svd256FileHeader)) return false;
    if (hdr.uq_offset < hdr.vt_offset + vt_bytes) return false;
    if (hdr.uscale_offset < hdr.uq_offset + uq_bytes) return false;
    if (hdr.total_bytes < hdr.uscale_offset + usc_bytes) return false;
    if (file_size_bytes > 0ULL && file_size_bytes < hdr.uscale_offset + usc_bytes) return false;
    return true;
}

inline uint64_t header_digest_u64(const Svd256FileHeader& hdr) noexcept {
    uint64_t h = 14695981039346656037ULL;
    const auto* p = reinterpret_cast<const uint8_t*>(&hdr);
    for (size_t i = 0; i < sizeof(Svd256FileHeader); ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Runtime env parsing (shared by engine startup agreement + runtime dispatch)
inline bool env_dspark_svd_head_enabled() noexcept {
    const char* v = std::getenv("DS41_DSPARK_SVD_HEAD");
    if (!v || !*v) return false;
    return std::atoi(v) != 0;
}

// Allowed rescore_k values: 0 (pure SVD), 64, 128, 256, 512. Default = 256 (clamped to nearest valid tier).
inline int canonicalize_svd_rescore_k(int k) noexcept {
    if (k <= 0) return 0;
    if (k <= 64) return 64;
    if (k <= 128) return 128;
    if (k <= 256) return 256;
    return 512;
}

inline int env_dspark_svd_rescore_k() noexcept {
    const char* v = std::getenv("DS41_DSPARK_SVD_RESCORE_K");
    if (!v || !*v) return 256;
    return canonicalize_svd_rescore_k(std::atoi(v));
}

// Pass 27D: Deduplicated Candidate-Union Rescore across batched `M` rows (`DS41_DSPARK_SVD_UNION=1`, default ON).
// Strictly 0-ULP bit-identical to per-row INT8 / Split-Nibble / BF16 rescore while loading each unique
// vocab weight row ONCE instead of up to `M` times (live GB10 M=80 K=256: 0.870 ms -> 0.269 ms, 3.23x!).
// Mode 1 (default): active for M >= 16 (C4/C8/C16, zero overhead on C1 M=5 which fits in L2).
// Mode 2: force active for all M >= 2 (A/B testing). Mode 0: disabled (legacy per-row).
inline int parse_dspark_svd_union_mode_str(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return 1; // default ON (M >= 16)
    if (std::strcmp(raw, "0") == 0 ||
        std::strcmp(raw, "off") == 0 ||
        std::strcmp(raw, "OFF") == 0 ||
        std::strcmp(raw, "false") == 0 ||
        std::strcmp(raw, "FALSE") == 0) {
        return 0;
    }
    if (std::strcmp(raw, "on") == 0 ||
        std::strcmp(raw, "ON") == 0 ||
        std::strcmp(raw, "true") == 0 ||
        std::strcmp(raw, "TRUE") == 0) {
        return 1;
    }
    const int v = std::atoi(raw);
    if (v <= 0) return 0;
    return (v >= 2) ? 2 : 1;
}

inline int env_dspark_svd_union_mode() noexcept {
    return parse_dspark_svd_union_mode_str(std::getenv("DS41_DSPARK_SVD_UNION"));
}

inline bool parse_dspark_svd_union_str(const char* raw) noexcept {
    return parse_dspark_svd_union_mode_str(raw) != 0;
}

inline bool env_dspark_svd_union_rescore() noexcept {
    return env_dspark_svd_union_mode() != 0;
}

// Reuses dead Stage-1 `d_z_f32` (`max_rows * max_rank` int32s >= 32,768) as `head[0..V-1]`
// and `d_cand_ids` in-place as `cand_next[0..M*rk-1]` -> ZERO extra device allocations, 100% Graph-safe!
inline bool can_use_svd_union_rescore(
    int M, int V, int max_rows, int max_rank, int union_mode = 1
) noexcept {
    if (union_mode <= 0) return false;
    const int min_m = (union_mode >= 2) ? 2 : 16;
    if (M < min_m || V <= 0 || max_rows <= 0 || max_rank <= 0) return false;
    return static_cast<size_t>(V) <= static_cast<size_t>(max_rows) * static_cast<size_t>(max_rank);
}

inline int svd_rescore_k_shift(int rk) noexcept {
    if (rk == 64)  return 6;
    if (rk == 128) return 7;
    if (rk == 256) return 8;
    if (rk == 512) return 9;
    return -1;
}

struct CandidateUnionStats {
    size_t total_pairs       = 0u;
    size_t valid_pairs       = 0u;
    size_t unique_vids       = 0u;
    int    max_row_deg       = 0;
    size_t bytes_per_row     = 0u;
    size_t bytes_union       = 0u;
    size_t saved_bytes       = 0u;
};

// Host-side reference / accounting helper for candidate-union deduplication.
inline CandidateUnionStats compute_candidate_union_stats(
    const int32_t* cand_ids,
    int M, int K_cand, int V, int H,
    int bytes_per_elem = 1
) noexcept {
    CandidateUnionStats st{};
    if (!cand_ids || M <= 0 || K_cand <= 0 || V <= 0 || H <= 0 || bytes_per_elem <= 0) {
        return st;
    }
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(K_cand);
    st.total_pairs = total;
    std::vector<int32_t> counts(static_cast<size_t>(V), 0);
    for (size_t i = 0u; i < total; ++i) {
        const int32_t vid = cand_ids[i];
        if (vid >= 0 && vid < V) {
            st.valid_pairs++;
            const int32_t c = ++counts[static_cast<size_t>(vid)];
            if (c == 1) st.unique_vids++;
            if (c > st.max_row_deg) st.max_row_deg = c;
        }
    }
    const size_t row_bytes = static_cast<size_t>(H) * static_cast<size_t>(bytes_per_elem);
    st.bytes_per_row = st.valid_pairs * row_bytes;
    st.bytes_union   = st.unique_vids * row_bytes;
    st.saved_bytes   = (st.bytes_per_row >= st.bytes_union) ? (st.bytes_per_row - st.bytes_union) : 0u;
    return st;
}

inline uint64_t dspark_fast_head_config_digest_u64(
    bool int4_head_on,
    bool svd_head_on,
    int  svd_rescore_k,
    uint64_t svd_file_digest_u64
) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(0x5031355348454144ULL); // "P15SHEAD"
    mix((int4_head_on ? 1ULL : 0ULL) | (svd_head_on ? 2ULL : 0ULL));
    mix(svd_head_on ? static_cast<uint64_t>(canonicalize_svd_rescore_k(svd_rescore_k)) : 0ULL);
    mix(svd_head_on ? svd_file_digest_u64 : 0ULL);
    return h;
}

#ifdef __CUDACC__

struct DsparkSvdHeadView {
    const __half*  vt           = nullptr; // [rank_svd, hidden_size] FP16
    const int8_t*  u_q          = nullptr; // [vocab_local, rank_svd] INT8
    const float*   u_scale      = nullptr; // [vocab_local] FP32
    int            vocab_local  = 0;
    int            vocab_offset = 0;
    int            hidden_size  = 0;
    int            rank_svd     = 0;
    uint64_t       digest_u64   = 0ULL;

    bool valid() const noexcept {
        return vt != nullptr && u_q != nullptr && u_scale != nullptr &&
               vocab_local > 0 && hidden_size > 0 && rank_svd > 0 &&
               ((hidden_size & 31) == 0) && ((rank_svd & 31) == 0) &&
               rank_svd <= 1024;
    }
};

struct DsparkSvdHeadScratch {
    float*   d_z_f32    = nullptr; // [max_rows, max_rank]
    int8_t*  d_z_q      = nullptr; // [max_rows, max_rank]
    float*   d_z_scale  = nullptr; // [max_rows]
    int32_t* d_cand_ids = nullptr; // [max_rows, max_rescore_k]
    int      max_rows      = 0;
    int      max_rank      = 0;
    int      max_rescore_k = 0;

    bool valid_for(int M, int R, int rescore_k) const noexcept {
        return d_z_f32 != nullptr && d_z_q != nullptr && d_z_scale != nullptr &&
               M > 0 && M <= max_rows && R > 0 && R <= max_rank &&
               (rescore_k <= 0 || (d_cand_ids != nullptr && rescore_k <= max_rescore_k));
    }
};

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint4 bf16_u4_to_fp16_u4(uint4 b4) {
    uint4 out;
    auto cvt2 = [](uint32_t b2_raw) -> uint32_t {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b2_raw));
        f.x = fmaxf(-65504.0f, fminf(65504.0f, f.x));
        f.y = fmaxf(-65504.0f, fminf(65504.0f, f.y));
        const __half2 h = __float22half2_rn(f);
        return *reinterpret_cast<const uint32_t*>(&h);
    };
    out.x = cvt2(b4.x);
    out.y = cvt2(b4.y);
    out.z = cvt2(b4.z);
    out.w = cvt2(b4.w);
    return out;
}

// ============================================================================
// Stage 1A: Small-M (M = 1..8) Project X [M, H] BF16 x Vt^T [H, R] FP16 -> Z [M, R]
// Reads Vt (2.62 MB) ONCE across all M rows with L2::evict_last!
// ============================================================================
template <int M_FIXED, bool EXACT_M>
__global__ __launch_bounds__(64, 8)
void dspark_svd_project_gemv_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, H]
    const __half* __restrict__ Vt,       // [R, H]
    float* __restrict__ Z,               // [M, R]
    int M, int R, int H
) {
    const int wid  = static_cast<int>(threadIdx.y); // 0..1 (2 warps/CTA => 128 CTAs for R=256!)
    const int lane = static_cast<int>(threadIdx.x);
    const int r    = static_cast<int>(blockIdx.x) * 2 + wid;
    if (r >= R) return;

    const int n8 = H >> 3;
    const uint4* vt_row = reinterpret_cast<const uint4*>(Vt + static_cast<size_t>(r) * H);
    const uint4* x_u4   = reinterpret_cast<const uint4*>(X);
    const uint64_t el   = dspark_int8::evict_last_pol();

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    for (int i = lane; i < n8; i += 32) {
        const uint4 vv = dspark_int8::ld_u4_evict(vt_row + i, el);
        const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
        const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
        const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vv.z));
        const float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vv.w));
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if (EXACT_M || m < M) {
                const uint4 xv = __ldg(x_u4 + static_cast<size_t>(m) * n8 + i);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc[m] = fmaf(x0.x, v0.x, fmaf(x0.y, v0.y,
                         fmaf(x1.x, v1.x, fmaf(x1.y, v1.y,
                         fmaf(x2.x, v2.x, fmaf(x2.y, v2.y,
                         fmaf(x3.x, v3.x, fmaf(x3.y, v3.y, acc[m]))))))));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        if (EXACT_M || m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) {
                Z[static_cast<size_t>(m) * R + r] = v;
            }
        }
    }
}

// ============================================================================
// Stage 1B: Batched-M (M >= 9) Blackwell BF16 TC MMA Project X [M, H] x Vt^T [H, R]
// Converts Vt FP16 -> BF16 on SMEM fill (100% overflow-free!), L2::evict_last!
// ============================================================================
template <int M_TILE, int N_TILE, int M_WARPS, int N_WARPS>
__global__ __launch_bounds__(M_WARPS * N_WARPS * 32, 2)
void dspark_svd_project_mma_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, H]
    const __half* __restrict__ Vt,       // [R, H]
    float* __restrict__ Z,               // [M, R]
    int M, int R, int H
) {
    constexpr int THREADS = M_WARPS * N_WARPS * 32;
    constexpr int WM_SUB  = (M_TILE / M_WARPS) / 16;
    constexpr int WN_SUB  = (N_TILE / N_WARPS) / 8;

    const int m_cta = static_cast<int>(blockIdx.y) * M_TILE;
    const int r_cta = static_cast<int>(blockIdx.x) * N_TILE;
    if (m_cta >= M || r_cta >= R) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int wm      = (warp_id / N_WARPS) * (M_TILE / M_WARPS);
    const int wn      = (warp_id % N_WARPS) * (N_TILE / N_WARPS);

    __shared__ __align__(16) uint4 smA[2][M_TILE][8];
    __shared__ __align__(16) uint4 smB[2][N_TILE][8];

    float d0[WM_SUB][WN_SUB], d1[WM_SUB][WN_SUB], d2[WM_SUB][WN_SUB], d3[WM_SUB][WN_SUB];
    #pragma unroll
    for (int mi = 0; mi < WM_SUB; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN_SUB; ++ni) {
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;
        }
    }

    const int n8_row = H >> 3;
    const int n_k64  = H >> 6;
    const uint4* x_u4  = reinterpret_cast<const uint4*>(X);
    const uint4* vt_u4 = reinterpret_cast<const uint4*>(Vt);
    const uint64_t el  = dspark_int8::evict_last_pol();

    auto load_tile = [&](int st, int k64) {
        #pragma unroll
        for (int u = tid; u < M_TILE * 8; u += THREADS) {
            const int r  = u >> 3;
            const int c  = u & 7;
            const int gm = m_cta + r;
            const uint4 raw = (gm < M)
                ? __ldg(x_u4 + static_cast<size_t>(gm) * n8_row + k64 * 8 + c)
                : make_uint4(0u, 0u, 0u, 0u);
            smA[st][r][c ^ (r & 7)] = bf16_u4_to_fp16_u4(raw);
        }
        #pragma unroll
        for (int u = tid; u < N_TILE * 8; u += THREADS) {
            const int r  = u >> 3;
            const int c  = u & 7;
            const int gr = r_cta + r;
            smB[st][r][c ^ (r & 7)] = (gr < R)
                ? dspark_int8::ld_u4_evict(vt_u4 + static_cast<size_t>(gr) * n8_row + k64 * 8 + c, el)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto run_mma = [&](int st) {
        if (m_cta + wm >= M) return;
        const int a_lane_r = lane & 15;
        const int a_lane_c = lane >> 4;
        const int b_lane_r = lane & 7;
        const int b_lane_c = (lane >> 3) & 1;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0[WM_SUB], a1[WM_SUB], a2[WM_SUB], a3[WM_SUB];
            #pragma unroll
            for (int mi = 0; mi < WM_SUB; ++mi) {
                if (m_cta + wm + mi * 16 < M) {
                    const int r = wm + mi * 16 + a_lane_r;
                    const int c = ks * 2 + a_lane_c;
                    dspark_int8::ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &smA[st][r][c ^ (r & 7)]);
                }
            }
            #pragma unroll
            for (int ni = 0; ni < WN_SUB; ++ni) {
                const int col = wn + ni * 8 + b_lane_r;
                const int bc  = ks * 2 + b_lane_c;
                uint32_t b0, b1;
                dspark_int8::ldmatrix_x2(b0, b1, &smB[st][col][bc ^ (col & 7)]);
                #pragma unroll
                for (int mi = 0; mi < WM_SUB; ++mi) {
                    if (m_cta + wm + mi * 16 < M) {
                        mma_m16n8k16_f16(
                            d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                            a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                    }
                }
            }
        }
    };

    if (n_k64 > 0) {
        load_tile(0, 0);
        __syncthreads();
    }
    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int cur = k64 & 1;
        const int nxt = cur ^ 1;
        if (k64 + 1 < n_k64) {
            load_tile(nxt, k64 + 1);
        }
        run_mma(cur);
        __syncthreads();
    }

    // Remainder K in (n_k64*64 .. H) when H is multiple of 32 but not 64
    if ((H & 32) != 0) {
        const int k_base = n_k64 * 8;
        #pragma unroll
        for (int u = tid; u < M_TILE * 4; u += THREADS) {
            const int r  = u >> 2;
            const int c  = u & 3;
            const int gm = m_cta + r;
            const uint4 raw = (gm < M)
                ? __ldg(x_u4 + static_cast<size_t>(gm) * n8_row + k_base + c)
                : make_uint4(0u, 0u, 0u, 0u);
            smA[0][r][c ^ (r & 7)] = bf16_u4_to_fp16_u4(raw);
        }
        #pragma unroll
        for (int u = tid; u < N_TILE * 4; u += THREADS) {
            const int r  = u >> 2;
            const int c  = u & 3;
            const int gr = r_cta + r;
            smB[0][r][c ^ (r & 7)] = (gr < R)
                ? dspark_int8::ld_u4_evict(vt_u4 + static_cast<size_t>(gr) * n8_row + k_base + c, el)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        if (m_cta + wm < M) {
            const int a_lane_r = lane & 15;
            const int a_lane_c = lane >> 4;
            const int b_lane_r = lane & 7;
            const int b_lane_c = (lane >> 3) & 1;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a0[WM_SUB], a1[WM_SUB], a2[WM_SUB], a3[WM_SUB];
                #pragma unroll
                for (int mi = 0; mi < WM_SUB; ++mi) {
                    if (m_cta + wm + mi * 16 < M) {
                        const int r = wm + mi * 16 + a_lane_r;
                        const int c = ks * 2 + a_lane_c;
                        dspark_int8::ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &smA[0][r][c ^ (r & 7)]);
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < WN_SUB; ++ni) {
                    const int col = wn + ni * 8 + b_lane_r;
                    const int bc  = ks * 2 + b_lane_c;
                    uint32_t b0, b1;
                    dspark_int8::ldmatrix_x2(b0, b1, &smB[0][col][bc ^ (col & 7)]);
                    #pragma unroll
                    for (int mi = 0; mi < WM_SUB; ++mi) {
                        if (m_cta + wm + mi * 16 < M) {
                            mma_m16n8k16_f16(
                                d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                                a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                        }
                    }
                }
            }
        }
    }

    if (m_cta + wm >= M) return;
    #pragma unroll
    for (int ni = 0; ni < WN_SUB; ++ni) {
        const int c0 = r_cta + wn + ni * 8 + t * 2;
        #pragma unroll
        for (int mi = 0; mi < WM_SUB; ++mi) {
            const int gr0 = m_cta + wm + mi * 16 + g;
            const int gr1 = gr0 + 8;
            if (gr0 < M) {
                if (c0 < R)     Z[static_cast<size_t>(gr0) * R + c0]     = d0[mi][ni];
                if (c0 + 1 < R) Z[static_cast<size_t>(gr0) * R + c0 + 1] = d1[mi][ni];
            }
            if (gr1 < M) {
                if (c0 < R)     Z[static_cast<size_t>(gr1) * R + c0]     = d2[mi][ni];
                if (c0 + 1 < R) Z[static_cast<size_t>(gr1) * R + c0 + 1] = d3[mi][ni];
            }
        }
    }
}

// ============================================================================
// Stage 1C: Per-row symmetric INT8 quantization of Z [M, R] -> Z_q [M, R] + Z_scale [M]
// ============================================================================
template <int = 0>
__global__ void dspark_svd_quantize_z_kernel(
    const float* __restrict__ Z,
    int8_t* __restrict__ Z_q,
    float* __restrict__ Z_scale,
    int M, int R
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* row = Z + static_cast<size_t>(m) * R;
    int8_t* dst      = Z_q + static_cast<size_t>(m) * R;

    float amax = 0.0f;
    for (int r = tid; r < R; r += blockDim.x) {
        const float v = fabsf(row[r]);
        if (isfinite(v)) amax = fmaxf(amax, v);
    }
    __shared__ float sm_max[256];
    sm_max[tid] = amax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_max[tid] = fmaxf(sm_max[tid], sm_max[tid + s]);
        __syncthreads();
    }
    const float sc = fmaxf(sm_max[0], 1e-7f) / 127.0f;
    const float inv_sc = 1.0f / sc;
    if (tid == 0) Z_scale[m] = sc;
    for (int r = tid; r < R; r += blockDim.x) {
        const float v = row[r];
        int q = isfinite(v) ? __float2int_rn(v * inv_sc) : 0;
        q = max(-127, min(127, q));
        dst[r] = static_cast<int8_t>(q);
    }
}

// ============================================================================
// Stage 2A: Small-M (M = 1..8) Multi-M __dp4a Screen (Reads U_q ONCE across M!)
// U_q [V_local, R] INT8 = 8.27 MB (L2::evict_last), Z_q [M, R] in SMEM!
// Handles ANY R multiple of 32 (up to 1024; optimized fast path for R == 256).
// ============================================================================
template <int M_FIXED, bool EXACT_M>
__global__ __launch_bounds__(128, 8)
void dspark_svd_screen_dp4a_kernel(
    const int8_t* __restrict__ Z_q,      // [M, R]
    const float* __restrict__ Z_scale,   // [M]
    const int8_t* __restrict__ U_q,      // [V, R] (16-byte aligned)
    const float* __restrict__ U_scale,   // [V]
    float* __restrict__ Y,               // [M, V]
    int M, int V, int R
) {
    const int lane     = static_cast<int>(threadIdx.x); // 0..31
    const int wid      = static_cast<int>(threadIdx.y); // 0..3
    const int tid      = wid * 32 + lane;
    const int sub_row  = lane >> 3; // 0..3 (4 vocab rows per warp)
    const int sub_lane = lane & 7;  // 0..7 (8 lanes per vocab row)
    const int v        = (static_cast<int>(blockIdx.x) * 4 + wid) * 4 + sub_row;

    const int n4_r = R >> 2; // R / 4 int32 words (64 for R=256)
    const int n16_r = R >> 4; // R / 16 uint4 loads (16 for R=256)

    // Stage Z_q[0..M-1, 0..R-1] in SMEM in chunks of 256 int8 (= 64 int32)
    __shared__ int32_t sm_z[M_FIXED][64];
    __shared__ float   sm_zsc[M_FIXED];
    if (tid < M_FIXED) {
        sm_zsc[tid] = (EXACT_M || tid < M) ? Z_scale[tid] : 0.0f;
    }

    int32_t acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0;

    const uint4* u_row = (v < V) ? reinterpret_cast<const uint4*>(U_q + static_cast<size_t>(v) * R) : nullptr;
    const uint64_t el  = dspark_int8::evict_last_pol();

    for (int r0 = 0; r0 < n4_r; r0 += 64) {
        const int chunk_i32 = min(64, n4_r - r0);
        for (int u = tid; u < M_FIXED * chunk_i32; u += 128) {
            const int m = u / chunk_i32;
            const int c = u - m * chunk_i32;
            if (EXACT_M || m < M) {
                const int32_t* z_i32 = reinterpret_cast<const int32_t*>(Z_q + static_cast<size_t>(m) * R);
                sm_z[m][c] = __ldg(z_i32 + r0 + c);
            } else {
                sm_z[m][c] = 0;
            }
        }
        __syncthreads();

        if (u_row != nullptr) {
            const int u16_base = r0 >> 2; // in uint4 (16-byte) units
            const int i0 = u16_base + sub_lane * 2;
            const int i1 = i0 + 1;
            const uint4 u0 = (i0 < n16_r) ? dspark_int8::ld_u4_evict(u_row + i0, el) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 u1 = (i1 < n16_r) ? dspark_int8::ld_u4_evict(u_row + i1, el) : make_uint4(0u, 0u, 0u, 0u);
            const int base_i = sub_lane * 8;
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                if (EXACT_M || m < M) {
                    int32_t a = acc[m];
                    a = __dp4a(static_cast<int32_t>(u0.x), sm_z[m][base_i + 0], a);
                    a = __dp4a(static_cast<int32_t>(u0.y), sm_z[m][base_i + 1], a);
                    a = __dp4a(static_cast<int32_t>(u0.z), sm_z[m][base_i + 2], a);
                    a = __dp4a(static_cast<int32_t>(u0.w), sm_z[m][base_i + 3], a);
                    a = __dp4a(static_cast<int32_t>(u1.x), sm_z[m][base_i + 4], a);
                    a = __dp4a(static_cast<int32_t>(u1.y), sm_z[m][base_i + 5], a);
                    a = __dp4a(static_cast<int32_t>(u1.z), sm_z[m][base_i + 6], a);
                    a = __dp4a(static_cast<int32_t>(u1.w), sm_z[m][base_i + 7], a);
                    acc[m] = a;
                }
            }
        }
        if (r0 + 64 < n4_r) __syncthreads();
    }

    const bool v_ok = (v < V);
    const float usc = (v_ok && sub_lane == 0) ? __ldg(U_scale + v) : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        if (EXACT_M || m < M) {
            int32_t a = acc[m];
            a += __shfl_down_sync(0xFFFFFFFFu, a, 4, 8);
            a += __shfl_down_sync(0xFFFFFFFFu, a, 2, 8);
            a += __shfl_down_sync(0xFFFFFFFFu, a, 1, 8);
            if (v_ok && sub_lane == 0) {
                Y[static_cast<size_t>(m) * V + v] = static_cast<float>(a) * sm_zsc[m] * usc;
            }
        }
    }
}

// ============================================================================
// Stage 2B: Batched-M (M >= 9) Native Blackwell INT8 TC MMA Screen
//   `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` directly on INT8 Z_q & U_q!
//   K_TILE = 128 bytes = 8 uint4s/row -> 0-conflict XOR swizzle, 2 K-tiles for R=256!
// ============================================================================
template <int M_TILE, int N_TILE, int M_WARPS, int N_WARPS>
__global__ __launch_bounds__(M_WARPS * N_WARPS * 32, 2)
void dspark_svd_screen_int8_mma_kernel(
    const int8_t* __restrict__ Z_q,      // [M, R]
    const float* __restrict__ Z_scale,   // [M]
    const int8_t* __restrict__ U_q,      // [V, R]
    const float* __restrict__ U_scale,   // [V]
    float* __restrict__ Y,               // [M, V]
    int M, int V, int R
) {
    constexpr int THREADS = M_WARPS * N_WARPS * 32;
    constexpr int WM_SUB  = (M_TILE / M_WARPS) / 16;
    constexpr int WN_SUB  = (N_TILE / N_WARPS) / 8;

    const int m_cta = static_cast<int>(blockIdx.y) * M_TILE;
    const int v_cta = static_cast<int>(blockIdx.x) * N_TILE;
    if (m_cta >= M || v_cta >= V) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int wm      = (warp_id / N_WARPS) * (M_TILE / M_WARPS);
    const int wn      = (warp_id % N_WARPS) * (N_TILE / N_WARPS);

    __shared__ __align__(16) uint4 smA[2][M_TILE][8];
    __shared__ __align__(16) uint4 smB[2][N_TILE][8];

    int32_t d0[WM_SUB][WN_SUB], d1[WM_SUB][WN_SUB], d2[WM_SUB][WN_SUB], d3[WM_SUB][WN_SUB];
    #pragma unroll
    for (int mi = 0; mi < WM_SUB; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN_SUB; ++ni) {
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0;
        }
    }

    const int n16_row = R >> 4; // R / 16 uint4s per row (16 for R=256)
    const int n_k128  = R >> 7; // R / 128 tiles (2 for R=256)
    const uint4* z_u4 = reinterpret_cast<const uint4*>(Z_q);
    const uint4* u_u4 = reinterpret_cast<const uint4*>(U_q);
    const uint64_t el = dspark_int8::evict_last_pol();

    auto load_k128 = [&](int st, int k128) {
        #pragma unroll
        for (int u = tid; u < M_TILE * 8; u += THREADS) {
            const int r  = u >> 3;
            const int c  = u & 7;
            const int gm = m_cta + r;
            smA[st][r][c ^ (r & 7)] = (gm < M)
                ? __ldg(z_u4 + static_cast<size_t>(gm) * n16_row + k128 * 8 + c)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int u = tid; u < N_TILE * 8; u += THREADS) {
            const int r  = u >> 3;
            const int c  = u & 7;
            const int gv = v_cta + r;
            smB[st][r][c ^ (r & 7)] = (gv < V)
                ? dspark_int8::ld_u4_evict(u_u4 + static_cast<size_t>(gv) * n16_row + k128 * 8 + c, el)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto run_mma_k128 = [&](int st, int k32_steps) {
        if (m_cta + wm >= M) return;
        const int a_lane_r = lane & 15;
        const int a_lane_c = lane >> 4;
        const int b_lane_r = lane & 7;
        const int b_lane_c = (lane >> 3) & 1;
        for (int ks = 0; ks < k32_steps; ++ks) {
            uint32_t a0[WM_SUB], a1[WM_SUB], a2[WM_SUB], a3[WM_SUB];
            #pragma unroll
            for (int mi = 0; mi < WM_SUB; ++mi) {
                if (m_cta + wm + mi * 16 < M) {
                    const int r = wm + mi * 16 + a_lane_r;
                    const int c = ks * 2 + a_lane_c;
                    dspark_int8::ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &smA[st][r][c ^ (r & 7)]);
                }
            }
            #pragma unroll
            for (int ni = 0; ni < WN_SUB; ++ni) {
                const int col = wn + ni * 8 + b_lane_r;
                const int bc  = ks * 2 + b_lane_c;
                uint32_t b0, b1;
                dspark_int8::ldmatrix_x2(b0, b1, &smB[st][col][bc ^ (col & 7)]);
                #pragma unroll
                for (int mi = 0; mi < WM_SUB; ++mi) {
                    if (m_cta + wm + mi * 16 < M) {
                        mma_m16n8k32_s8(
                            d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                            a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                    }
                }
            }
        }
    };

    if (n_k128 > 0) {
        load_k128(0, 0);
        __syncthreads();
    }
    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int cur = k128 & 1;
        const int nxt = cur ^ 1;
        if (k128 + 1 < n_k128) {
            load_k128(nxt, k128 + 1);
        }
        run_mma_k128(cur, 4);
        __syncthreads();
    }

    const int rem_k32 = (R & 127) >> 5;
    if (rem_k32 > 0) {
        const int rem_u4 = rem_k32 * 2;
        const int base_u4 = n_k128 * 8;
        for (int u = tid; u < M_TILE * rem_u4; u += THREADS) {
            const int r  = u / rem_u4;
            const int c  = u - r * rem_u4;
            const int gm = m_cta + r;
            smA[0][r][c ^ (r & 7)] = (gm < M)
                ? __ldg(z_u4 + static_cast<size_t>(gm) * n16_row + base_u4 + c)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        for (int u = tid; u < N_TILE * rem_u4; u += THREADS) {
            const int r  = u / rem_u4;
            const int c  = u - r * rem_u4;
            const int gv = v_cta + r;
            smB[0][r][c ^ (r & 7)] = (gv < V)
                ? dspark_int8::ld_u4_evict(u_u4 + static_cast<size_t>(gv) * n16_row + base_u4 + c, el)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        run_mma_k128(0, rem_k32);
    }

    if (m_cta + wm >= M) return;
    #pragma unroll
    for (int ni = 0; ni < WN_SUB; ++ni) {
        const int c0 = v_cta + wn + ni * 8 + t * 2;
        const float u0 = (c0 < V)     ? __ldg(U_scale + c0)     : 0.0f;
        const float u1 = (c0 + 1 < V) ? __ldg(U_scale + c0 + 1) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < WM_SUB; ++mi) {
            const int gr0 = m_cta + wm + mi * 16 + g;
            const int gr1 = gr0 + 8;
            if (gr0 < M) {
                const float zs0 = __ldg(Z_scale + gr0);
                if (c0 < V)     Y[static_cast<size_t>(gr0) * V + c0]     = static_cast<float>(d0[mi][ni]) * zs0 * u0;
                if (c0 + 1 < V) Y[static_cast<size_t>(gr0) * V + c0 + 1] = static_cast<float>(d1[mi][ni]) * zs0 * u1;
            }
            if (gr1 < M) {
                const float zs1 = __ldg(Z_scale + gr1);
                if (c0 < V)     Y[static_cast<size_t>(gr1) * V + c0]     = static_cast<float>(d2[mi][ni]) * zs1 * u0;
                if (c0 + 1 < V) Y[static_cast<size_t>(gr1) * V + c0 + 1] = static_cast<float>(d3[mi][ni]) * zs1 * u1;
            }
        }
    }
}

// ============================================================================
// Stage 3A: Fast Coalesced Interleaved-Strided Top-K Shortlist Extractor
//   - Grid = (N_CTAS=32, M), Block = 128 threads (4 warps).
//   - Each CTA owns disjoint 32-token interleaved tiles `v = (tile*32 + cta)*32 + lane`
//     (128B coalesced bursts AND spreads clustered ASCII/common token IDs uniformly
//     across all 32 CTAs!).
//   - Each CTA extracts its exact Top-PER_CTA (`PER_CTA` in {2, 4, 8, 16}) and
//     writes directly to `cand_ids[m, cta * PER_CTA + 0..PER_CTA-1]` -> ZERO
//     inter-block sync, ZERO duplicate vocab IDs!
// ============================================================================
template <int PER_CTA>
__global__ __launch_bounds__(128, 8)
void dspark_svd_strided_topk_kernel(
    const float* __restrict__ approx_logits, // [M, V]
    int32_t* __restrict__ cand_ids,          // [M, N_CTAS * PER_CTA]
    int M, int V, int n_ctas
) {
    static_assert(PER_CTA == 2 || PER_CTA == 4 || PER_CTA == 8 || PER_CTA == 16,
                  "PER_CTA must be 2, 4, 8, or 16");
    const int cta  = static_cast<int>(blockIdx.x);
    const int m    = static_cast<int>(blockIdx.y);
    if (cta >= n_ctas || m >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const float* row = approx_logits + static_cast<size_t>(m) * V;
    const float neg_inf = -3.4e38f;

    // Each thread maintains a tiny sorted register top-K (descending) over its strided items
    constexpr int T_K = (PER_CTA <= 4) ? PER_CTA : 4;
    float   tv[T_K];
    int32_t ti[T_K];
    #pragma unroll
    for (int k = 0; k < T_K; ++k) { tv[k] = neg_inf; ti[k] = -1; }

    const int n_tiles = (V + 31) >> 5;
    for (int tile = cta + wid * n_ctas; tile < n_tiles; tile += n_ctas * 4) {
        const int v = (tile << 5) + lane;
        if (v < V) {
            const float val = __ldg(row + v);
            if (isfinite(val) && val > tv[T_K - 1]) {
                int pos = T_K - 1;
                while (pos > 0 && val > tv[pos - 1]) {
                    tv[pos] = tv[pos - 1];
                    ti[pos] = ti[pos - 1];
                    --pos;
                }
                tv[pos] = val;
                ti[pos] = v;
            }
        }
    }

    // Spill thread top-T_K into SMEM (128 * T_K <= 512 entries = 4 KB!) and select exact CTA Top-PER_CTA
    __shared__ float   sm_v[128 * T_K];
    __shared__ int32_t sm_i[128 * T_K];
    #pragma unroll
    for (int k = 0; k < T_K; ++k) {
        sm_v[k * 128 + tid] = tv[k];
        sm_i[k * 128 + tid] = ti[k];
    }
    __syncthreads();

    // Iterative parallel argmax across 128*T_K candidates PER_CTA times (PER_CTA <= 16 -> ~2 us!)
    __shared__ float   red_v[128];
    __shared__ int32_t red_idx[128];

    const int out_base = m * (n_ctas * PER_CTA) + cta * PER_CTA;
    for (int out_k = 0; out_k < PER_CTA; ++out_k) {
        float   bv = neg_inf;
        int32_t bi = -1;
        #pragma unroll
        for (int p = 0; p < T_K; ++p) {
            const int idx = p * 128 + tid;
            const float vv = sm_v[idx];
            if (vv > bv) { bv = vv; bi = idx; }
        }
        red_v[tid]   = bv;
        red_idx[tid] = bi;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) {
                if (red_v[tid + s] > red_v[tid]) {
                    red_v[tid]   = red_v[tid + s];
                    red_idx[tid] = red_idx[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int win_pos = red_idx[0];
            if (win_pos >= 0 && sm_i[win_pos] >= 0) {
                cand_ids[out_base + out_k] = sm_i[win_pos];
                sm_v[win_pos] = neg_inf;
            } else {
                cand_ids[out_base + out_k] = -1;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Stage 3B: Exact In-Place Rescore of K_cand Shortlisted Rows Using INT8 Head
//   Reads ONLY `K_cand * H` bytes (`0.65 MB` for K=128, `1.31 MB` for K=256!)
//   from resident `cert_int8_head` and overwrites `Y[m, vid]` in-place!
// ============================================================================
template <int = 0>
__global__ __launch_bounds__(128, 8)
void dspark_svd_rescore_int8_inplace_kernel(
    const __nv_bfloat16* __restrict__ X,        // [M, H]
    const int32_t* __restrict__ cand_ids,       // [M, K_cand]
    const int8_t* __restrict__ W_int8,          // [V, H]
    const float* __restrict__ row_scale,        // [V]
    float* __restrict__ Y,                      // [M, V] (updated in-place!)
    int M, int V, int H, int K_cand
) {
    const int m    = static_cast<int>(blockIdx.y);
    const int wid  = static_cast<int>(threadIdx.y); // 4 warps/CTA
    const int lane = static_cast<int>(threadIdx.x);
    const int c    = static_cast<int>(blockIdx.x) * 4 + wid;
    if (m >= M || c >= K_cand) return;

    const int32_t vid = cand_ids[static_cast<size_t>(m) * K_cand + c];
    if (vid < 0 || vid >= V) return;

    const int n16 = H >> 4;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W_int8 + static_cast<size_t>(vid) * H);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * H);
    const uint64_t ef = dspark_int8::evict_first_pol();

    float acc = 0.0f;
    for (int i = lane; i < n16; i += 32) {
        const uint4 wq = dspark_int8::ld_u4_evict(w_u4 + i, ef);
        const uint4 x0 = __ldg(x_u4 + (i << 1));
        const uint4 x1 = __ldg(x_u4 + (i << 1) + 1);

        auto dot4 = [](uint32_t w32, uint32_t xb0, uint32_t xb1) -> float {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb0));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb1));
            return fmaf(static_cast<float>(static_cast<int8_t>(w32 & 0xFFu)), f0.x,
                   fmaf(static_cast<float>(static_cast<int8_t>((w32 >> 8) & 0xFFu)), f0.y,
                   fmaf(static_cast<float>(static_cast<int8_t>((w32 >> 16) & 0xFFu)), f1.x,
                        static_cast<float>(static_cast<int8_t>((w32 >> 24) & 0xFFu)) * f1.y)));
        };
        acc += dot4(wq.x, x0.x, x0.y);
        acc += dot4(wq.y, x0.z, x0.w);
        acc += dot4(wq.z, x1.x, x1.y);
        acc += dot4(wq.w, x1.z, x1.w);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        Y[static_cast<size_t>(m) * V + vid] = acc * __ldg(row_scale + vid);
    }
}

// Pass 20D-2: 0-ULP bit-identical Stage-3 INT8 rescore directly from 2-plane Split-Nibble
// `[hi4 | lo4]` layout (same 1 B/elem DRAM read, decouples `DS41_CERT_SPLIT_NIBBLE=1` from DSpark SVD!)
template <int = 0>
__global__ __launch_bounds__(128, 8)
void dspark_svd_rescore_split_nibble_inplace_kernel(
    const __nv_bfloat16* __restrict__ X,        // [M, H]
    const int32_t* __restrict__ cand_ids,       // [M, K_cand]
    const uint8_t* __restrict__ W_hi4,          // [V, H/2]
    const uint8_t* __restrict__ W_lo4,          // [V, H/2]
    const float* __restrict__ row_scale,        // [V]
    float* __restrict__ Y,                      // [M, V] (updated in-place!)
    int M, int V, int H, int K_cand
) {
    const int m    = static_cast<int>(blockIdx.y);
    const int wid  = static_cast<int>(threadIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int c    = static_cast<int>(blockIdx.x) * 4 + wid;
    if (m >= M || c >= K_cand) return;

    const int32_t vid = cand_ids[static_cast<size_t>(m) * K_cand + c];
    if (vid < 0 || vid >= V) return;

    const int n16 = H >> 4;
    const size_t row_off = static_cast<size_t>(vid) * static_cast<size_t>(H >> 1);
    const uint2* hi_u2 = reinterpret_cast<const uint2*>(W_hi4 + row_off);
    const uint2* lo_u2 = reinterpret_cast<const uint2*>(W_lo4 + row_off);
    const uint4* x_u4  = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * H);

    auto recon_i8x4 = [](uint32_t hi16, uint32_t lo16) -> uint32_t {
        const uint32_t h0 = hi16 & 0xFFu;
        const uint32_t h1 = (hi16 >> 8) & 0xFFu;
        const uint32_t l0 = lo16 & 0xFFu;
        const uint32_t l1 = (lo16 >> 8) & 0xFFu;
        const uint32_t b0 = (((h0 & 0x0Fu) << 4) | (l0 & 0x0Fu)) ^ 0x80u;
        const uint32_t b1 = ((h0 & 0xF0u) | (l0 >> 4)) ^ 0x80u;
        const uint32_t b2 = (((h1 & 0x0Fu) << 4) | (l1 & 0x0Fu)) ^ 0x80u;
        const uint32_t b3 = ((h1 & 0xF0u) | (l1 >> 4)) ^ 0x80u;
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };
    auto dot4 = [](uint32_t w32, uint32_t xb0, uint32_t xb1) -> float {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb0));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb1));
        return fmaf(static_cast<float>(static_cast<int8_t>(w32 & 0xFFu)), f0.x,
               fmaf(static_cast<float>(static_cast<int8_t>((w32 >> 8) & 0xFFu)), f0.y,
               fmaf(static_cast<float>(static_cast<int8_t>((w32 >> 16) & 0xFFu)), f1.x,
                    static_cast<float>(static_cast<int8_t>((w32 >> 24) & 0xFFu)) * f1.y)));
    };

    float acc = 0.0f;
    for (int i = lane; i < n16; i += 32) {
        const uint2 hb = __ldg(hi_u2 + i);
        const uint2 lb = __ldg(lo_u2 + i);
        const uint4 x0 = __ldg(x_u4 + (i << 1));
        const uint4 x1 = __ldg(x_u4 + (i << 1) + 1);
        acc += dot4(recon_i8x4(hb.x,        lb.x),        x0.x, x0.y);
        acc += dot4(recon_i8x4(hb.x >> 16,  lb.x >> 16),  x0.z, x0.w);
        acc += dot4(recon_i8x4(hb.y,        lb.y),        x1.x, x1.y);
        acc += dot4(recon_i8x4(hb.y >> 16,  lb.y >> 16),  x1.z, x1.w);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        Y[static_cast<size_t>(m) * V + vid] = acc * __ldg(row_scale + vid);
    }
}

// BF16 fallback rescore when `cert_int8_head` is not bound
template <int = 0>
__global__ __launch_bounds__(128, 8)
void dspark_svd_rescore_bf16_inplace_kernel(
    const __nv_bfloat16* __restrict__ X,        // [M, H]
    const int32_t* __restrict__ cand_ids,       // [M, K_cand]
    const __nv_bfloat16* __restrict__ W_bf16,   // [V, H]
    float* __restrict__ Y,                      // [M, V] (updated in-place!)
    int M, int V, int H, int K_cand
) {
    const int m    = static_cast<int>(blockIdx.y);
    const int wid  = static_cast<int>(threadIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int c    = static_cast<int>(blockIdx.x) * 4 + wid;
    if (m >= M || c >= K_cand) return;

    const int32_t vid = cand_ids[static_cast<size_t>(m) * K_cand + c];
    if (vid < 0 || vid >= V) return;

    const int n8 = H >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W_bf16 + static_cast<size_t>(vid) * H);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * H);
    const uint64_t ef = dspark_int8::evict_first_pol();

    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = dspark_int8::ld_u4_evict(w_u4 + i, ef);
        const uint4 xv = __ldg(x_u4 + i);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        acc = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y,
              fmaf(x1.x, w1.x, fmaf(x1.y, w1.y,
              fmaf(x2.x, w2.x, fmaf(x2.y, w2.y,
              fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc))))))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        Y[static_cast<size_t>(m) * V + vid] = acc;
    }
}

// ============================================================================
// Pass 27D: Stage 3B-Union — 0-ULP Bit-Exact Candidate-Union Deduplicated Rescore
//   - Reuses dead Stage-1 `sc.d_z_f32` (`>= V` int32s) as `head[0..V-1]` and
//     in-place `sc.d_cand_ids` as `cand_next[0..M*K_cand-1]` -> ZERO extra VRAM,
//     100% CUDA-Graph-capturable!
//   - Loads each unique vocab row `vid` ONCE (evict_first when deg <= 8 to keep
//     SVD `Vt`/`U_q` resident in L2; L1-cached `__ldg` when deg > 8 so hot tokens
//     appearing in 20..80 rows pay 1 DRAM read total!).
//   - Computes IDENTICAL FP32 dot4 + warp-shuffle reduction order per `(m, vid)` ->
//     0-ULP bit-for-bit identical to the per-row INT8, Split-Nibble, and BF16 kernels!
// ============================================================================
template <int = 0>
__global__ void dspark_svd_union_init_kernel(
    int32_t* __restrict__ head,
    int V
) {
    const int tid    = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    for (int v = tid; v < V; v += stride) {
        head[v] = -1;
    }
}

template <int = 0>
__global__ void dspark_svd_union_scatter_kernel(
    int32_t* __restrict__ cand_next, // input: cand_ids[m*K_cand + c]; output: next idx (-1 = end)
    int32_t* __restrict__ head,      // [V], initialized to -1
    int N_total, int V
) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= N_total) return;
    const int32_t vid = cand_next[idx];
    if (vid >= 0 && vid < V) {
        const int32_t prev = atomicExch(head + vid, idx);
        cand_next[idx] = prev;
    } else {
        cand_next[idx] = -1;
    }
}

template <int = 0>
__global__ __launch_bounds__(128, 6)
void dspark_svd_rescore_int8_union_kernel(
    const __nv_bfloat16* __restrict__ X,        // [M, H]
    const int32_t* __restrict__ head,           // [V] linked-list head (-1 if absent)
    const int32_t* __restrict__ cand_next,      // [M * K_cand] linked-list next ptrs
    const int8_t* __restrict__ W_int8,          // [V, H]
    const float* __restrict__ row_scale,        // [V]
    float* __restrict__ Y,                      // [M, V] (updated in-place!)
    int M, int V, int H, int K_cand, int k_shift
) {
    const int lane        = static_cast<int>(threadIdx.x); // 0..31
    const int wid         = static_cast<int>(threadIdx.y); // 0..3
    const int global_warp = static_cast<int>(blockIdx.x) * 4 + wid;
    const int total_warps = static_cast<int>(gridDim.x) * 4;
    const int sub_id      = static_cast<int>(blockIdx.y);
    const int num_subs    = static_cast<int>(gridDim.y);
    const int n16         = H >> 4;
    const int n8          = H >> 3;
    const uint4* x_base   = reinterpret_cast<const uint4*>(X);
    const uint64_t ef     = dspark_int8::evict_first_pol();

    auto dot4 = [](uint32_t w32, uint32_t xb0, uint32_t xb1) -> float {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb0));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb1));
        return fmaf(static_cast<float>(static_cast<int8_t>(w32 & 0xFFu)), f0.x,
               fmaf(static_cast<float>(static_cast<int8_t>((w32 >> 8) & 0xFFu)), f0.y,
               fmaf(static_cast<float>(static_cast<int8_t>((w32 >> 16) & 0xFFu)), f1.x,
                    static_cast<float>(static_cast<int8_t>((w32 >> 24) & 0xFFu)) * f1.y)));
    };

    // Interleaved 1-vocab-row-per-warp + `gridDim.y` sub-wave chunk parallelism:
    //   - Cold/low-deg vids (<= 4 rows): handled solely by sub_id==0 with 1 DRAM read (`evict_first`).
    //   - Hot/high-deg vids (up to M rows): split across `num_subs` parallel warps sharing L2 (`__ldg`)!
    for (int vid = global_warp; vid < V; vid += total_warps) {
        int32_t cur = __ldg(head + vid);
        if (cur < 0) continue;

        // Advance to this sub-wave's first 4-row chunk
        for (int skip = 0; skip < sub_id * 4 && cur >= 0; ++skip) {
            cur = __ldg(cand_next + cur);
        }
        if (cur < 0) continue;

        const uint4* w_u4 = reinterpret_cast<const uint4*>(W_int8 + static_cast<size_t>(vid) * H);
        const float rsc   = (lane == 0) ? __ldg(row_scale + vid) : 0.0f;
        const bool multi_sub_or_chunk = (sub_id > 0);
        int chunk_idx = 0;

        while (cur >= 0) {
            int m0 = -1, m1 = -1, m2 = -1, m3 = -1;
            int cnt = 0;
            while (cur >= 0 && cnt < 4) {
                const int m = (k_shift >= 0) ? (cur >> k_shift) : (cur / K_cand);
                cur = __ldg(cand_next + cur);
                if (m >= 0 && m < M) {
                    if (cnt == 0) m0 = m;
                    else if (cnt == 1) m1 = m;
                    else if (cnt == 2) m2 = m;
                    else m3 = m;
                    ++cnt;
                }
            }
            if (cnt == 0) break;
            const bool use_cache = multi_sub_or_chunk || (chunk_idx > 0) || (cur >= 0);
            ++chunk_idx;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            const size_t o0 = static_cast<size_t>(m0) * n8;
            const size_t o1 = (cnt >= 2) ? (static_cast<size_t>(m1) * n8) : 0u;
            const size_t o2 = (cnt >= 3) ? (static_cast<size_t>(m2) * n8) : 0u;
            const size_t o3 = (cnt >= 4) ? (static_cast<size_t>(m3) * n8) : 0u;

            for (int i = lane; i < n16; i += 32) {
                const uint4 wq = use_cache ? __ldg(w_u4 + i) : dspark_int8::ld_u4_evict(w_u4 + i, ef);
                const int j0 = i << 1;
                {
                    const uint4 xv0 = __ldg(x_base + o0 + j0);
                    const uint4 xv1 = __ldg(x_base + o0 + j0 + 1);
                    a0 += dot4(wq.x, xv0.x, xv0.y); a0 += dot4(wq.y, xv0.z, xv0.w);
                    a0 += dot4(wq.z, xv1.x, xv1.y); a0 += dot4(wq.w, xv1.z, xv1.w);
                }
                if (cnt >= 2) {
                    const uint4 xv0 = __ldg(x_base + o1 + j0);
                    const uint4 xv1 = __ldg(x_base + o1 + j0 + 1);
                    a1 += dot4(wq.x, xv0.x, xv0.y); a1 += dot4(wq.y, xv0.z, xv0.w);
                    a1 += dot4(wq.z, xv1.x, xv1.y); a1 += dot4(wq.w, xv1.z, xv1.w);
                }
                if (cnt >= 3) {
                    const uint4 xv0 = __ldg(x_base + o2 + j0);
                    const uint4 xv1 = __ldg(x_base + o2 + j0 + 1);
                    a2 += dot4(wq.x, xv0.x, xv0.y); a2 += dot4(wq.y, xv0.z, xv0.w);
                    a2 += dot4(wq.z, xv1.x, xv1.y); a2 += dot4(wq.w, xv1.z, xv1.w);
                }
                if (cnt >= 4) {
                    const uint4 xv0 = __ldg(x_base + o3 + j0);
                    const uint4 xv1 = __ldg(x_base + o3 + j0 + 1);
                    a3 += dot4(wq.x, xv0.x, xv0.y); a3 += dot4(wq.y, xv0.z, xv0.w);
                    a3 += dot4(wq.z, xv1.x, xv1.y); a3 += dot4(wq.w, xv1.z, xv1.w);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
                if (cnt >= 2) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
                if (cnt >= 3) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
                if (cnt >= 4) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
            }
            if (lane == 0) {
                Y[static_cast<size_t>(m0) * V + vid] = a0 * rsc;
                if (cnt >= 2) Y[static_cast<size_t>(m1) * V + vid] = a1 * rsc;
                if (cnt >= 3) Y[static_cast<size_t>(m2) * V + vid] = a2 * rsc;
                if (cnt >= 4) Y[static_cast<size_t>(m3) * V + vid] = a3 * rsc;
            }
            // Skip `(num_subs - 1) * 4` items belonging to sibling sub-waves
            for (int skip = 0; skip < (num_subs - 1) * 4 && cur >= 0; ++skip) {
                cur = __ldg(cand_next + cur);
            }
        }
    }
}

template <int = 0>
__global__ __launch_bounds__(128, 6)
void dspark_svd_rescore_split_nibble_union_kernel(
    const __nv_bfloat16* __restrict__ X,        // [M, H]
    const int32_t* __restrict__ head,           // [V]
    const int32_t* __restrict__ cand_next,      // [M * K_cand]
    const uint8_t* __restrict__ W_hi4,          // [V, H/2]
    const uint8_t* __restrict__ W_lo4,          // [V, H/2]
    const float* __restrict__ row_scale,        // [V]
    float* __restrict__ Y,                      // [M, V] (updated in-place!)
    int M, int V, int H, int K_cand, int k_shift
) {
    const int lane        = static_cast<int>(threadIdx.x);
    const int wid         = static_cast<int>(threadIdx.y);
    const int global_warp = static_cast<int>(blockIdx.x) * 4 + wid;
    const int total_warps = static_cast<int>(gridDim.x) * 4;
    const int sub_id      = static_cast<int>(blockIdx.y);
    const int num_subs    = static_cast<int>(gridDim.y);
    const int n16         = H >> 4;
    const int n8          = H >> 3;
    const uint4* x_base   = reinterpret_cast<const uint4*>(X);

    auto recon_i8x4 = [](uint32_t hi16, uint32_t lo16) -> uint32_t {
        const uint32_t h0 = hi16 & 0xFFu;
        const uint32_t h1 = (hi16 >> 8) & 0xFFu;
        const uint32_t l0 = lo16 & 0xFFu;
        const uint32_t l1 = (lo16 >> 8) & 0xFFu;
        const uint32_t b0 = (((h0 & 0x0Fu) << 4) | (l0 & 0x0Fu)) ^ 0x80u;
        const uint32_t b1 = ((h0 & 0xF0u) | (l0 >> 4)) ^ 0x80u;
        const uint32_t b2 = (((h1 & 0x0Fu) << 4) | (l1 & 0x0Fu)) ^ 0x80u;
        const uint32_t b3 = ((h1 & 0xF0u) | (l1 >> 4)) ^ 0x80u;
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };
    auto dot4 = [](uint32_t w32, uint32_t xb0, uint32_t xb1) -> float {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb0));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb1));
        return fmaf(static_cast<float>(static_cast<int8_t>(w32 & 0xFFu)), f0.x,
               fmaf(static_cast<float>(static_cast<int8_t>((w32 >> 8) & 0xFFu)), f0.y,
               fmaf(static_cast<float>(static_cast<int8_t>((w32 >> 16) & 0xFFu)), f1.x,
                    static_cast<float>(static_cast<int8_t>((w32 >> 24) & 0xFFu)) * f1.y)));
    };

    for (int vid = global_warp; vid < V; vid += total_warps) {
        int32_t cur = __ldg(head + vid);
        if (cur < 0) continue;
        for (int skip = 0; skip < sub_id * 4 && cur >= 0; ++skip) {
            cur = __ldg(cand_next + cur);
        }
        if (cur < 0) continue;

        const size_t row_off = static_cast<size_t>(vid) * static_cast<size_t>(H >> 1);
        const uint2* hi_u2   = reinterpret_cast<const uint2*>(W_hi4 + row_off);
        const uint2* lo_u2   = reinterpret_cast<const uint2*>(W_lo4 + row_off);
        const float rsc      = (lane == 0) ? __ldg(row_scale + vid) : 0.0f;

        while (cur >= 0) {
            int m0 = -1, m1 = -1, m2 = -1, m3 = -1;
            int cnt = 0;
            while (cur >= 0 && cnt < 4) {
                const int m = (k_shift >= 0) ? (cur >> k_shift) : (cur / K_cand);
                cur = __ldg(cand_next + cur);
                if (m >= 0 && m < M) {
                    if (cnt == 0) m0 = m;
                    else if (cnt == 1) m1 = m;
                    else if (cnt == 2) m2 = m;
                    else m3 = m;
                    ++cnt;
                }
            }
            if (cnt == 0) break;

            const size_t o0 = static_cast<size_t>(m0) * n8;
            const size_t o1 = (cnt >= 2) ? (static_cast<size_t>(m1) * n8) : 0u;
            const size_t o2 = (cnt >= 3) ? (static_cast<size_t>(m2) * n8) : 0u;
            const size_t o3 = (cnt >= 4) ? (static_cast<size_t>(m3) * n8) : 0u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

            for (int i = lane; i < n16; i += 32) {
                const uint2 hb = __ldg(hi_u2 + i);
                const uint2 lb = __ldg(lo_u2 + i);
                const uint32_t wx = recon_i8x4(hb.x,       lb.x);
                const uint32_t wy = recon_i8x4(hb.x >> 16, lb.x >> 16);
                const uint32_t wz = recon_i8x4(hb.y,       lb.y);
                const uint32_t ww = recon_i8x4(hb.y >> 16, lb.y >> 16);
                const int j0 = i << 1;
                {
                    const uint4 xv0 = __ldg(x_base + o0 + j0);
                    const uint4 xv1 = __ldg(x_base + o0 + j0 + 1);
                    a0 += dot4(wx, xv0.x, xv0.y); a0 += dot4(wy, xv0.z, xv0.w);
                    a0 += dot4(wz, xv1.x, xv1.y); a0 += dot4(ww, xv1.z, xv1.w);
                }
                if (cnt >= 2) {
                    const uint4 xv0 = __ldg(x_base + o1 + j0);
                    const uint4 xv1 = __ldg(x_base + o1 + j0 + 1);
                    a1 += dot4(wx, xv0.x, xv0.y); a1 += dot4(wy, xv0.z, xv0.w);
                    a1 += dot4(wz, xv1.x, xv1.y); a1 += dot4(ww, xv1.z, xv1.w);
                }
                if (cnt >= 3) {
                    const uint4 xv0 = __ldg(x_base + o2 + j0);
                    const uint4 xv1 = __ldg(x_base + o2 + j0 + 1);
                    a2 += dot4(wx, xv0.x, xv0.y); a2 += dot4(wy, xv0.z, xv0.w);
                    a2 += dot4(wz, xv1.x, xv1.y); a2 += dot4(ww, xv1.z, xv1.w);
                }
                if (cnt >= 4) {
                    const uint4 xv0 = __ldg(x_base + o3 + j0);
                    const uint4 xv1 = __ldg(x_base + o3 + j0 + 1);
                    a3 += dot4(wx, xv0.x, xv0.y); a3 += dot4(wy, xv0.z, xv0.w);
                    a3 += dot4(wz, xv1.x, xv1.y); a3 += dot4(ww, xv1.z, xv1.w);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
                if (cnt >= 2) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
                if (cnt >= 3) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
                if (cnt >= 4) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
            }
            if (lane == 0) {
                Y[static_cast<size_t>(m0) * V + vid] = a0 * rsc;
                if (cnt >= 2) Y[static_cast<size_t>(m1) * V + vid] = a1 * rsc;
                if (cnt >= 3) Y[static_cast<size_t>(m2) * V + vid] = a2 * rsc;
                if (cnt >= 4) Y[static_cast<size_t>(m3) * V + vid] = a3 * rsc;
            }
            for (int skip = 0; skip < (num_subs - 1) * 4 && cur >= 0; ++skip) {
                cur = __ldg(cand_next + cur);
            }
        }
    }
}

template <int = 0>
__global__ __launch_bounds__(128, 6)
void dspark_svd_rescore_bf16_union_kernel(
    const __nv_bfloat16* __restrict__ X,        // [M, H]
    const int32_t* __restrict__ head,           // [V]
    const int32_t* __restrict__ cand_next,      // [M * K_cand]
    const __nv_bfloat16* __restrict__ W_bf16,   // [V, H]
    float* __restrict__ Y,                      // [M, V] (updated in-place!)
    int M, int V, int H, int K_cand, int k_shift
) {
    const int lane        = static_cast<int>(threadIdx.x);
    const int wid         = static_cast<int>(threadIdx.y);
    const int global_warp = static_cast<int>(blockIdx.x) * 4 + wid;
    const int total_warps = static_cast<int>(gridDim.x) * 4;
    const int sub_id      = static_cast<int>(blockIdx.y);
    const int num_subs    = static_cast<int>(gridDim.y);
    const int n8          = H >> 3;
    const uint4* x_base   = reinterpret_cast<const uint4*>(X);
    const uint64_t ef     = dspark_int8::evict_first_pol();

    for (int vid = global_warp; vid < V; vid += total_warps) {
        int32_t cur = __ldg(head + vid);
        if (cur < 0) continue;
        for (int skip = 0; skip < sub_id * 4 && cur >= 0; ++skip) {
            cur = __ldg(cand_next + cur);
        }
        if (cur < 0) continue;

        const uint4* w_u4 = reinterpret_cast<const uint4*>(W_bf16 + static_cast<size_t>(vid) * H);
        const bool multi_sub_or_chunk = (sub_id > 0);
        int chunk_idx = 0;

        while (cur >= 0) {
            int m0 = -1, m1 = -1, m2 = -1, m3 = -1;
            int cnt = 0;
            while (cur >= 0 && cnt < 4) {
                const int m = (k_shift >= 0) ? (cur >> k_shift) : (cur / K_cand);
                cur = __ldg(cand_next + cur);
                if (m >= 0 && m < M) {
                    if (cnt == 0) m0 = m;
                    else if (cnt == 1) m1 = m;
                    else if (cnt == 2) m2 = m;
                    else m3 = m;
                    ++cnt;
                }
            }
            if (cnt == 0) break;
            const bool use_cache = multi_sub_or_chunk || (chunk_idx > 0) || (cur >= 0);
            ++chunk_idx;

            const size_t o0 = static_cast<size_t>(m0) * n8;
            const size_t o1 = (cnt >= 2) ? (static_cast<size_t>(m1) * n8) : 0u;
            const size_t o2 = (cnt >= 3) ? (static_cast<size_t>(m2) * n8) : 0u;
            const size_t o3 = (cnt >= 4) ? (static_cast<size_t>(m3) * n8) : 0u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

            for (int i = lane; i < n8; i += 32) {
                const uint4 wv = use_cache ? __ldg(w_u4 + i) : dspark_int8::ld_u4_evict(w_u4 + i, ef);
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
                auto accum = [&](size_t off_x, float& acc) {
                    const uint4 xv = __ldg(x_base + off_x + i);
                    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                    acc = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y,
                          fmaf(x1.x, w1.x, fmaf(x1.y, w1.y,
                          fmaf(x2.x, w2.x, fmaf(x2.y, w2.y,
                          fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc))))))));
                };
                accum(o0, a0);
                if (cnt >= 2) accum(o1, a1);
                if (cnt >= 3) accum(o2, a2);
                if (cnt >= 4) accum(o3, a3);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
                if (cnt >= 2) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
                if (cnt >= 3) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
                if (cnt >= 4) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
            }
            if (lane == 0) {
                Y[static_cast<size_t>(m0) * V + vid] = a0;
                if (cnt >= 2) Y[static_cast<size_t>(m1) * V + vid] = a1;
                if (cnt >= 3) Y[static_cast<size_t>(m2) * V + vid] = a2;
                if (cnt >= 4) Y[static_cast<size_t>(m3) * V + vid] = a3;
            }
            for (int skip = 0; skip < (num_subs - 1) * 4 && cur >= 0; ++skip) {
                cur = __ldg(cand_next + cur);
            }
        }
    }
}

// ============================================================================
// Unified Entry Point: 100% CUDA-Graph-Capturable L2-Resident SVD Draft Head
// ============================================================================
inline bool launch_dspark_svd_head(
    const __nv_bfloat16* d_x,           // [M, H]
    const DsparkSvdHeadView& svd,       // Vt [R, H] FP16 + U_q [V, R] INT8 + U_scale [V]
    const DsparkSvdHeadScratch& sc,     // preallocated scratch
    float* d_y,                         // [M, V] output FP32 logits
    int M, int V, int H,
    int rescore_k,                      // 0, 64, 128, 256, 512
    const int8_t* d_rescore_w_int8,     // nullable (preferred fast INT8 rescore, or [hi4|lo4] if split)
    const float*  d_rescore_rscale,     // nullable
    const __nv_bfloat16* d_rescore_bf16,// nullable fallback
    cudaStream_t stream,
    bool d_rescore_split_nibble = false
) {
    const int rk = canonicalize_svd_rescore_k(rescore_k);
    if (!d_x || !svd.valid() || !d_y || M <= 0 || V <= 0 || H <= 0 ||
        svd.vocab_local != V || svd.hidden_size != H ||
        !sc.valid_for(M, svd.rank_svd, rk) ||
        ((reinterpret_cast<uintptr_t>(d_x) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(svd.vt) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(svd.u_q) & 15u) != 0u)) {
        return false;
    }

    const int R = svd.rank_svd;

    // Stage 1: Z = X @ Vt^T -> [M, R] FP32
    if (M <= 8) {
        const dim3 grid((R + 1) / 2, 1);
        const dim3 block(32, 2);
        if (M == 5) {
            dspark_svd_project_gemv_kernel<5, true><<<grid, block, 0, stream>>>(
                d_x, svd.vt, sc.d_z_f32, M, R, H);
        } else if (M == 7) {
            dspark_svd_project_gemv_kernel<7, true><<<grid, block, 0, stream>>>(
                d_x, svd.vt, sc.d_z_f32, M, R, H);
        } else if (M == 1) {
            dspark_svd_project_gemv_kernel<1, true><<<grid, block, 0, stream>>>(
                d_x, svd.vt, sc.d_z_f32, M, R, H);
        } else if (M <= 4) {
            dspark_svd_project_gemv_kernel<4, false><<<grid, block, 0, stream>>>(
                d_x, svd.vt, sc.d_z_f32, M, R, H);
        } else {
            dspark_svd_project_gemv_kernel<8, false><<<grid, block, 0, stream>>>(
                d_x, svd.vt, sc.d_z_f32, M, R, H);
        }
    } else {
        const int gx32 = (R + 31) / 32;
        if (M <= 16) {
            dspark_svd_project_mma_kernel<16, 32, 1, 4><<<dim3(gx32, 1), 128, 0, stream>>>(
                d_x, svd.vt, sc.d_z_f32, M, R, H);
        } else if (M <= 32) {
            dspark_svd_project_mma_kernel<32, 32, 2, 4><<<dim3(gx32, 1), 256, 0, stream>>>(
                d_x, svd.vt, sc.d_z_f32, M, R, H);
        } else if (M <= 64) {
            dspark_svd_project_mma_kernel<64, 32, 4, 2><<<dim3(gx32, 1), 256, 0, stream>>>(
                d_x, svd.vt, sc.d_z_f32, M, R, H);
        } else {
            dspark_svd_project_mma_kernel<64, 32, 4, 2><<<dim3(gx32, (M + 63) / 64), 256, 0, stream>>>(
                d_x, svd.vt, sc.d_z_f32, M, R, H);
        }
    }

    // Stage 1C: Quantize Z [M, R] -> Z_q [M, R] INT8 + Z_scale [M]
    dspark_svd_quantize_z_kernel<><<<M, 256, 0, stream>>>(
        sc.d_z_f32, sc.d_z_q, sc.d_z_scale, M, R);

    // Stage 2: Y = (Z_q @ U_q^T) * Z_scale * U_scale -> [M, V] FP32
    if (M <= 8) {
        const dim3 grid((V + 15) / 16, 1);
        const dim3 block(32, 4);
        if (M == 5) {
            dspark_svd_screen_dp4a_kernel<5, true><<<grid, block, 0, stream>>>(
                sc.d_z_q, sc.d_z_scale, svd.u_q, svd.u_scale, d_y, M, V, R);
        } else if (M == 7) {
            dspark_svd_screen_dp4a_kernel<7, true><<<grid, block, 0, stream>>>(
                sc.d_z_q, sc.d_z_scale, svd.u_q, svd.u_scale, d_y, M, V, R);
        } else if (M == 1) {
            dspark_svd_screen_dp4a_kernel<1, true><<<grid, block, 0, stream>>>(
                sc.d_z_q, sc.d_z_scale, svd.u_q, svd.u_scale, d_y, M, V, R);
        } else if (M <= 4) {
            dspark_svd_screen_dp4a_kernel<4, false><<<grid, block, 0, stream>>>(
                sc.d_z_q, sc.d_z_scale, svd.u_q, svd.u_scale, d_y, M, V, R);
        } else {
            dspark_svd_screen_dp4a_kernel<8, false><<<grid, block, 0, stream>>>(
                sc.d_z_q, sc.d_z_scale, svd.u_q, svd.u_scale, d_y, M, V, R);
        }
    } else {
        const int gx64 = (V + 63) / 64;
        if (M <= 16) {
            dspark_svd_screen_int8_mma_kernel<16, 64, 1, 8><<<dim3(gx64, 1), 256, 0, stream>>>(
                sc.d_z_q, sc.d_z_scale, svd.u_q, svd.u_scale, d_y, M, V, R);
        } else if (M <= 32) {
            dspark_svd_screen_int8_mma_kernel<32, 64, 2, 4><<<dim3(gx64, 1), 256, 0, stream>>>(
                sc.d_z_q, sc.d_z_scale, svd.u_q, svd.u_scale, d_y, M, V, R);
        } else if (M <= 48) {
            dspark_svd_screen_int8_mma_kernel<48, 64, 3, 4><<<dim3(gx64, 1), 384, 0, stream>>>(
                sc.d_z_q, sc.d_z_scale, svd.u_q, svd.u_scale, d_y, M, V, R);
        } else if (M <= 64) {
            dspark_svd_screen_int8_mma_kernel<64, 64, 4, 2><<<dim3(gx64, 1), 256, 0, stream>>>(
                sc.d_z_q, sc.d_z_scale, svd.u_q, svd.u_scale, d_y, M, V, R);
        } else if (M <= 80) {
            const int gx32 = (V + 31) / 32;
            dspark_svd_screen_int8_mma_kernel<80, 32, 5, 2><<<dim3(gx32, 1), 320, 0, stream>>>(
                sc.d_z_q, sc.d_z_scale, svd.u_q, svd.u_scale, d_y, M, V, R);
        } else if (M <= 96) {
            dspark_svd_screen_int8_mma_kernel<96, 64, 6, 2><<<dim3(gx64, 1), 384, 0, stream>>>(
                sc.d_z_q, sc.d_z_scale, svd.u_q, svd.u_scale, d_y, M, V, R);
        } else {
            dspark_svd_screen_int8_mma_kernel<128, 64, 4, 2><<<dim3(gx64, (M + 127) / 128), 256, 0, stream>>>(
                sc.d_z_q, sc.d_z_scale, svd.u_q, svd.u_scale, d_y, M, V, R);
        }
    }

    // Stage 3 (optional): Exact in-place rescore of Top-K_cand shortlisted rows
    if (rk > 0 && ((d_rescore_w_int8 != nullptr && d_rescore_rscale != nullptr) || d_rescore_bf16 != nullptr)) {
        constexpr int kCtas = 32;
        if (rk == 64) {
            dspark_svd_strided_topk_kernel<2><<<dim3(kCtas, M), 128, 0, stream>>>(d_y, sc.d_cand_ids, M, V, kCtas);
        } else if (rk == 128) {
            dspark_svd_strided_topk_kernel<4><<<dim3(kCtas, M), 128, 0, stream>>>(d_y, sc.d_cand_ids, M, V, kCtas);
        } else if (rk == 256) {
            dspark_svd_strided_topk_kernel<8><<<dim3(kCtas, M), 128, 0, stream>>>(d_y, sc.d_cand_ids, M, V, kCtas);
        } else {
            dspark_svd_strided_topk_kernel<16><<<dim3(kCtas, M), 128, 0, stream>>>(d_y, sc.d_cand_ids, M, V, kCtas);
        }
        const int union_mode = env_dspark_svd_union_mode();
        const bool use_union = can_use_svd_union_rescore(M, V, sc.max_rows, sc.max_rank, union_mode);
        if (use_union) {
            int32_t* d_head = reinterpret_cast<int32_t*>(sc.d_z_f32);
            const int init_grid = (V + 255) / 256;
            dspark_svd_union_init_kernel<><<<(init_grid > 128 ? 128 : init_grid), 256, 0, stream>>>(
                d_head, V);
            const int n_total = M * rk;
            dspark_svd_union_scatter_kernel<><<<(n_total + 255) / 256, 256, 0, stream>>>(
                sc.d_cand_ids, d_head, n_total, V);
            const int max_union_ctas = (V + 3) / 4;
            const int union_ctas = (max_union_ctas > 256) ? 256 : ((max_union_ctas > 0) ? max_union_ctas : 1);
            const int num_subs = (M >= 32) ? 4 : ((M >= 12) ? 2 : 1);
            const int k_shift = svd_rescore_k_shift(rk);
            const dim3 ug(union_ctas, num_subs);
            const dim3 ub(32, 4);
            if (d_rescore_w_int8 != nullptr && d_rescore_rscale != nullptr && ((H & 15) == 0)) {
                if (d_rescore_split_nibble) {
                    const uint8_t* hi4 = reinterpret_cast<const uint8_t*>(d_rescore_w_int8);
                    const uint8_t* lo4 = hi4 + static_cast<size_t>(V) * static_cast<size_t>(H >> 1);
                    dspark_svd_rescore_split_nibble_union_kernel<><<<ug, ub, 0, stream>>>(
                        d_x, d_head, sc.d_cand_ids, hi4, lo4, d_rescore_rscale, d_y, M, V, H, rk, k_shift);
                } else {
                    dspark_svd_rescore_int8_union_kernel<><<<ug, ub, 0, stream>>>(
                        d_x, d_head, sc.d_cand_ids, d_rescore_w_int8, d_rescore_rscale, d_y, M, V, H, rk, k_shift);
                }
            } else {
                dspark_svd_rescore_bf16_union_kernel<><<<ug, ub, 0, stream>>>(
                    d_x, d_head, sc.d_cand_ids, d_rescore_bf16, d_y, M, V, H, rk, k_shift);
            }
        } else {
            const dim3 rg((rk + 3) / 4, M);
            const dim3 rb(32, 4);
            if (d_rescore_w_int8 != nullptr && d_rescore_rscale != nullptr && ((H & 15) == 0)) {
                if (d_rescore_split_nibble) {
                    const uint8_t* hi4 = reinterpret_cast<const uint8_t*>(d_rescore_w_int8);
                    const uint8_t* lo4 = hi4 + static_cast<size_t>(V) * static_cast<size_t>(H >> 1);
                    dspark_svd_rescore_split_nibble_inplace_kernel<><<<rg, rb, 0, stream>>>(
                        d_x, sc.d_cand_ids, hi4, lo4, d_rescore_rscale, d_y, M, V, H, rk);
                } else {
                    dspark_svd_rescore_int8_inplace_kernel<><<<rg, rb, 0, stream>>>(
                        d_x, sc.d_cand_ids, d_rescore_w_int8, d_rescore_rscale, d_y, M, V, H, rk);
                }
            } else {
                dspark_svd_rescore_bf16_inplace_kernel<><<<rg, rb, 0, stream>>>(
                    d_x, sc.d_cand_ids, d_rescore_bf16, d_y, M, V, H, rk);
            }
        }
    }
    return true;
}

#endif // __CUDACC__

} // namespace ds41::runtime::dspark_svd
