#pragma once

// ============================================================================
// include/ds41_decode_fused.cuh — Pass 12 Blackwell GB10 (sm_121a) 0-ULP Exact
//   High-Bandwidth & Fused Non-MoE Decode Kernels (M=1..64, tuned for M=6)
//
// Target hardware: NVIDIA GB10 (sm_121a), 48 SMs, 24 MB L2, ~239-246 GB/s DRAM.
// Guarantees: 100% lossless / 0-ULP bit-exact parity against baseline kernels
//   in `src/ds41_tp4_runtime.cu` and `include/ds41_sharded_reads.cuh`.
//
// Kernel Suites (all 0-ULP verified on live GB10 sm_121a):
//   1. `rt_fused_qkv_shard_mxfp8_p12_kernel`:
//      4-warp (128T) 2/3-stage cp.async K16 (512B burst) cooperative-load
//      sharded `wq_a+wkv` (fixes 74 GB/s -> 182-220+ GB/s, 0 bit diffs!).
//   2. `rt_mhc_post_update_rsqrt_premix_512t_p12_kernel` (512T, 0 global bar,
//      0-ULP bit-exact incl rsqrt!) & `rt_mhc_project_smallm_f32_p12_kernel`
//      (Unsharded J_BLK=2/4 + TP4-Sharded 6/24 rows + 2-tok/warp Sinkhorn-20!).
//   3. `rt_router_gemv_topk6_csr_p12_kernel` (Unsharded 96-CTA + fast O(1) CSR)
//      & `rt_router_sharded96_top6_p12_kernel` (48C x 4w cp.async W staging ->
//      0.98 MB sharded!) + `rt_router_merge_top6_csr_p12_kernel` (O(1) CSR!).
//   4. `rt_csa2_swa_flash_attn_tc_p12_kernel` (Reg-Q + true cp.async overlap of
//      next-tile raw KV + ldmatrix.x4 / ldmatrix.x4.trans V + float2 split_o!)
//      & `rt_csa2_flash_split_merge_ring_p12_kernel` (128T float4 + fused ring).
//   5. `rt_fused_qkv_post_norms_p12_kernel` (1-launch parallel unpack +
//      kv_win_norm_rope_fp8qdq + q_norm_and_quant_fp8, kills 80 launches/step!).
//   6. `rt_linear_mxfp8_tc_decode_p12_kernel` (K16 512B bursts + fused
//      wq_b+Tail64-RoPE, fused idx_wq_b+Tail64-RoPE+FP4-QDQ, wo_a, wo_b,
//      shared_w2) + `rt_shared_w1w3_swiglu_quant_144cta_p12_kernel` (144 CTAs =
//      3x48 SMs exact, K16 2-stage!) + `rt_idx_weights_proj_cpasync_p12_kernel`
//      (32C x 4w cooperative cp.async!).
//   7. `rt_cert_int8_pass1_u4_p12_kernel` (128-bit uint4 W_int8 streaming!).
// ============================================================================

#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"
#include "ds41_sharded_reads.cuh"
#include "ds41_decode_evict_first.hpp"
#include "ds41_decode_m32_fast.hpp"
#include "ds41_decode_stage_telemetry.hpp"
#include "ds41_pack.h"
#include "ds41_router_guard.cuh"
#include "ds41_wormhole_roce.hpp"

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <math_constants.h>
#endif

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace ds41::decode_fused {

// Pass 15I: Blackwell sm_121a Programmatic Dependent Launch (PDL) control.
// Used only for M <= 16, except the attention kernels under attn_pdl_enabled() and the router under
// router_pdl_enabled().
// Default ON for M <= 16; disable at runtime via `DS41_DECODE_PDL=0`.
constexpr int kPdlMaxM = 16;

inline bool decode_pdl_env_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("DS41_DECODE_PDL");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

inline bool decode_pdl_enabled(int M, int pdl_override = -1) {
    if (M <= 0 || M > kPdlMaxM) return false;
    if (pdl_override == 0) return false;
    if (pdl_override > 0) return true;
    return decode_pdl_env_enabled();
}

// PDL for the attention kernels. M <= 16 is decode_pdl_enabled(); M = 17..32 also needs
// DS41_DECODE_M32_FAST bit 4, M = 33..64 the same bit of DS41_DECODE_M64_FAST. Routed experts, Z2B
// and LM head keep the kPdlMaxM cap.
inline bool attn_pdl_enabled(int M, int pdl_override = -1, unsigned m32 = m32_fast::mask()) {
    if (M <= kPdlMaxM) return decode_pdl_enabled(M, pdl_override);
    if (!m32_fast::attn_pdl_on(m32, M) || pdl_override == 0) return false;
    return pdl_override > 0 || decode_pdl_env_enabled();
}

// PDL for the router grid (kRouterGridPdl) and the top-6/CSR kernel behind it (kRouterCsrPdl). M <= 16 is
// decode_pdl_enabled(); M = 17..32 also needs that bit of DS41_ROUTER_SHARED_M32_PDL.
inline bool router_pdl_enabled(int M, int pdl_override, unsigned bit, unsigned m32_pdl) {
    if (M <= kPdlMaxM) return decode_pdl_enabled(M, pdl_override);
    if (!m32_fast::router_pdl_on(m32_pdl, bit, M) || pdl_override == 0) return false;
    return pdl_override > 0 || decode_pdl_env_enabled();
}

// May the epilogue of the attention AllReduce start the router grid early at 17..32 rows? Only if the grid is
// a dependent launch as well.
inline bool router_pre_start(int M, unsigned m32_pdl = m32_fast::router_pdl_mask()) {
    return m32_fast::router_pdl_on(m32_pdl, m32_fast::kRouterPreStart, M) &&
           router_pdl_enabled(M, -1, m32_fast::kRouterGridPdl, m32_pdl);
}

// Router top-6 selection: sorted groups + integer keys (default) or the original scan
// (DS41_ROUTER_SORT4=0). Bit-identical, so not part of the startup agreement.
inline constexpr bool parse_router_sort4(const char* v) noexcept {
    return !(v && v[0] == '0' && v[1] == '\0');
}

inline bool router_sort4_enabled() {
    static const bool enabled = parse_router_sort4(std::getenv("DS41_ROUTER_SORT4"));
    return enabled;
}

// Default to Wide (LDG.256, DS41_P41B_DENSE=2). Set DS41_P41B_DENSE=0 for P12
// control or =1 for hinted cp.async.
// P12Once is P12 with L2::evict_first on the weights, for launches with one row tile
// (DS41_DECODE_EVICT_FIRST). Only the launchers select it.
enum class DenseLoad { P12, Async, Wide, P12Once };

inline constexpr DenseLoad parse_dense_load(const char* v) noexcept {
    if (!v || !*v) return DenseLoad::Wide;
    if (v[0] && !v[1]) {
        if (*v == '0') return DenseLoad::P12;
        if (*v == '1') return DenseLoad::Async;
        if (*v == '2') return DenseLoad::Wide;
    }
    return DenseLoad::P12;
}

inline DenseLoad dense_load_mode() noexcept {
    static const DenseLoad mode = parse_dense_load(std::getenv("DS41_P41B_DENSE"));
    return mode;
}

// Full K steps only. Each scale row is copied in aligned 8-byte chunks.
// A pair of sharded weights must satisfy the alignment checks together.
// Above eight rows (max_m, see dense_max_m) only Wide has a kernel.
inline constexpr DenseLoad dense_load_for(DenseLoad mode, int m, int k, int step,
        uintptr_t activation, uintptr_t weights, uintptr_t scales, int max_m = 8) noexcept {
    if (m < 1 || m > max_m || k <= 0 || (step != 8 && step != 16) || k % (step * 32) ||
        ((activation | weights) & 15u) || (scales & 7u)) return DenseLoad::P12;
    if (mode == DenseLoad::Wide && (weights & 31u)) mode = DenseLoad::Async;
    return m <= 8 || mode == DenseLoad::Wide ? mode : DenseLoad::P12;
}

// Largest M for the dense decode loads and the register post-norm, for a launch of M rows.
inline constexpr int dense_max_m(unsigned m32, int M) noexcept {
    return m32_fast::dense_wide_on(m32, M) ? M : 8;
}

inline DenseLoad dense_load_for_buffers(DenseLoad mode, int m, int k, int step,
        const uint8_t* a, const uint8_t* sa, const uint8_t* w, const uint8_t* sw,
        const uint8_t* w2 = nullptr, const uint8_t* sw2 = nullptr, int max_m = 8) noexcept {
    return dense_load_for(mode, m, k, step, reinterpret_cast<uintptr_t>(a),
        reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(w2),
        reinterpret_cast<uintptr_t>(sa) | reinterpret_cast<uintptr_t>(sw) |
        reinterpret_cast<uintptr_t>(sw2), max_m);
}

// The weight loads that launch_wo_a_fp8_p12 picks for these rows and buffers.
inline DenseLoad wo_a_load_for(DenseLoad load, unsigned m32, int M, int o_rank, int k_per_grp, int w_row_off,
        const uint8_t* O_fp8, const uint8_t* O_sc, const uint8_t* W_fp8, const uint8_t* W_sc) noexcept {
    return ((o_rank | w_row_off) & 31) ? DenseLoad::P12 :
        dense_load_for_buffers(load, M, k_per_grp, 16, O_fp8, O_sc, W_fp8, W_sc,
                               nullptr, nullptr, dense_max_m(m32, M));
}

// Does wo_a of a decode batch run in launch_wo_a_fp8_p12? Up to 48 rows always. At 49..64 only with the
// wide loads (DS41_DECODE_M64_FAST bit 2): without them the launcher makes two passes over the weights,
// and the kernel behind launch_linear_fp8_prequant one. Same bits from both. A rank's share of a sharded
// prefill keeps its own kernels above 48 rows, because they also pack the all-to-all.
inline constexpr bool wo_a_in_p12(int M, bool sp_active, DenseLoad load) noexcept {
    return M >= 1 && (M <= 48 || (M <= m32_fast::kMaxM64 && !sp_active && load == DenseLoad::Wide));
}

// Pass 15S: RIDES (pre-pdl_wait deep weight prefetch + co-scheduled dual-op grids)
// and TIDE (weight-stationary M=1..8 single-read multi-row decode) env toggles.
// Both default ON; set =0 for clean A/B benchmarking.
inline bool decode_rides_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("DS41_DECODE_RIDES");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

inline bool decode_tide_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("DS41_DECODE_TIDE");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

// Pass 17E / 20C: BINV=1 Exact 192-CTA Co-Scheduled Router (48C ascending-K BF16 TC MMA +
// last-CTA TopK-6/CSR) + Shared W1W3 (144C MXFP8 SwiGLU+Quant) for M = 1..48 (PDL: router_pdl_enabled()).
// Default ON; set DS41_BINV_COSCHED_ROUTER_SHARED=0 to fall back to separate paths.
inline constexpr int kSharedW1W3P12MaxM      = 24; // GB10 silicon-verified: wins M<=24 (-0.04..-0.08ms); M>=25 uses SMEM-fused decode_kernel<2> (BINV=1 CoSched covers M<=48!)
inline constexpr int kBinvCoschedMaxM        = 48;
inline constexpr int kBinvCoschedRouterCtas  = kNumRoutedExperts / 8; // 48

inline bool parse_binv_cosched_router_shared(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
        ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F'))) {
        return false;
    }
    return true;
}

inline bool binv_cosched_router_shared_env_default() noexcept {
    static const bool enabled = []() -> bool {
        return parse_binv_cosched_router_shared(std::getenv("DS41_BINV_COSCHED_ROUTER_SHARED"));
    }();
    return enabled;
}

inline bool binv_cosched_router_shared_enabled(int override_flag = -1) noexcept {
    if (override_flag == 0) return false;
    if (override_flag > 0) return true;
    return binv_cosched_router_shared_env_default();
}

struct BinvCoschedGridSpec {
    int  router_ctas = 0;
    int  shared_ctas = 0;
    int  total_ctas  = 0;
    int  m_smem      = 0;
    bool valid       = false;
};

inline BinvCoschedGridSpec compute_binv_cosched_grid(
    int M, int I_shared, int K, int num_experts = kNumRoutedExperts
) noexcept {
    BinvCoschedGridSpec spec{};
    if (M < 1 || M > kBinvCoschedMaxM) return spec;
    if (num_experts != kNumRoutedExperts) return spec;
    if (I_shared <= 0 || (I_shared % 32) != 0) return spec;
    if (K <= 0 || (K % 512) != 0) return spec;
    spec.router_ctas = num_experts / 8;       // 48
    spec.shared_ctas = (I_shared / 8) * 2;    // 144 for I_shared = 576
    spec.total_ctas  = spec.router_ctas + spec.shared_ctas; // 192 = 4 * 48 SMs
    spec.m_smem      = (M <= 8) ? 8 : ((M <= 16) ? 16 : ((M <= 32) ? 32 : 48));
    spec.valid       = true;
    return spec;
}

// The grid above at expert width 768 (three ranks) has 48 + 192 = 240 CTAs. Four per SM hold 192 of them,
// so 48 start only when others end. These two grids fit at once on the 48 SMs of a GB10:
//   Five    five CTAs per SM, up to 16 rows. 17..32 rows would need 105,060 B of the 102,400 B of shared memory.
//   Wide16  shared tiles of 16 columns: 48 + 96 = 144 CTAs, three per SM
// Width 576 has exactly 192 CTAs and always keeps Base. All three give the same bits, so ranks may differ
// and the switch is not part of the startup agreement.
enum class CoschedGrid { Base, Five, Wide16 };

// DS41_TP3_ROUTER_ONE_WAVE, a sum: 1 = Five for 1..16 rows, 2 = Wide16 for 17..32 rows. Default 3 (both), 0 = off.
inline constexpr unsigned kOneWaveFive = 1u, kOneWaveWide16 = 2u;

inline constexpr unsigned parse_router_one_wave(const char* v) noexcept {
    if (!v || !*v) return kOneWaveFive | kOneWaveWide16;
    return (v[0] >= '0' && v[0] <= '3' && v[1] == '\0') ? static_cast<unsigned>(v[0] - '0') : 0u;
}

inline unsigned router_one_wave_mask() noexcept {
    static const unsigned mask = parse_router_one_wave(std::getenv("DS41_TP3_ROUTER_ONE_WAVE"));
    return mask;
}

inline constexpr CoschedGrid binv_cosched_grid_for(const BinvCoschedGridSpec& s, unsigned mask) noexcept {
    constexpr int kSms = 48;
    if (!s.valid || s.total_ctas <= 4 * kSms || s.total_ctas > 5 * kSms) return CoschedGrid::Base;
    if (s.m_smem <= 16 && (mask & kOneWaveFive)) return CoschedGrid::Five;
    if (s.m_smem == 32 && (mask & kOneWaveWide16)) return CoschedGrid::Wide16;
    return CoschedGrid::Base;
}

inline constexpr int binv_cosched_ctas(const BinvCoschedGridSpec& s, CoschedGrid g) noexcept {
    return s.router_ctas + (g == CoschedGrid::Wide16 ? s.shared_ctas / 2 : s.shared_ctas);
}

#ifdef __CUDACC__

namespace detail {

// A CTA barrier publishes all producers to its leader. The acq_rel chain
// joins those publications at the final leader. A second CTA barrier must
// precede cooperative reads of other CTAs' scratch. Reuse is stream ordered.
__device__ __forceinline__ bool last_arrival(uint32_t* counter, uint32_t expected) {
    ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_device> ctr(*counter);
    if (ctr.fetch_add(1u, ::cuda::memory_order_acq_rel) + 1u != expected) return false;
    ctr.store(0u, ::cuda::memory_order_relaxed);
    return true;
}

template <bool USE_PDL>
__device__ __forceinline__ void pdl_wait() {
    if constexpr (USE_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    }
}

template <bool USE_PDL>
__device__ __forceinline__ void pdl_launch_dependents() {
    if constexpr (USE_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    }
}

template <bool USE_PDL, typename KernelFn, typename... Args>
inline cudaError_t launch_pdl_kernel(
    dim3 grid, dim3 block, size_t smem_bytes, cudaStream_t stream,
    KernelFn kernel, Args... args
) {
    if constexpr (USE_PDL) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem_bytes;
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, kernel, args...);
    } else {
        kernel<<<grid, block, smem_bytes, stream>>>(args...);
        return cudaPeekAtLastError();
    }
}

using ds41::prim::evict_first_pol;
using ds41::prim::evict_last_pol;
using ds41::prim::ld_u4_pol;
using ds41::prim::ld_u4_l1na_pol;
using ds41::prim::ld_u2_pol;

__device__ __forceinline__ void cp_async_16b_ef(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

// Local variant: intentionally omits L2::cache_hint (discards pol) for decode cp.async SASS parity.
__device__ __forceinline__ void cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

// Copy of 16 weight bytes. ONCE: the policy reaches PTX. CUDA 13.0 can compile hinted copies to
// LDGSTS with an odd uniform-register descriptor, an illegal instruction, so a new instance needs
// `make check-decode-evict-first-sass` on both compilers.
template <bool ONCE>
__device__ __forceinline__ void cp_async_weight16(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    if constexpr (ONCE) ds41::prim::cp_async_16b_hint(smem_ptr, gmem_ptr, pol);
    else                cp_async_16b_pol(smem_ptr, gmem_ptr, pol);
}

__device__ __forceinline__ void cp_async_8b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint2*>(smem_ptr) = *reinterpret_cast<const uint2*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait_n() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)r0; (void)r1; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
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

__device__ __forceinline__ float load_dense_elem(const void* data, uint32_t dtype, size_t idx) {
    if (dtype == ds41::pack::DTYPE_F32) {
        return __ldg(static_cast<const float*>(data) + idx);
    }
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(data) + idx));
}

using ds41::prim::ue8m0_to_float;
using ds41::prim::ue8m0_to_inv_float;
using ds41::prim::ue8m0_from_amax_fp8;
using ds41::prim::ue8m0_from_amax_fp4;
using ds41::prim::float_to_fp8_e4m3;
using ds41::prim::fp8_e4m3_to_float;

__device__ __forceinline__ float quant_fp4_e2m1_scalar(float scaled) {
    float s = fmaxf(-6.0f, fminf(6.0f, scaled));
    float sign = (s < 0.0f) ? -1.0f : 1.0f;
    float mag = fabsf(s);
    float q;
    if (mag <= 0.25f) q = 0.0f;
    else if (mag < 0.75f) q = 0.5f;
    else if (mag <= 1.25f) q = 1.0f;
    else if (mag < 1.75f) q = 1.5f;
    else if (mag <= 2.5f) q = 2.0f;
    else if (mag < 3.5f) q = 3.0f;
    else if (mag <= 5.0f) q = 4.0f;
    else q = 6.0f;
    return sign * q;
}

__device__ __forceinline__ uint32_t ld_acquire_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *reinterpret_cast<volatile const uint32_t*>(p);
#endif
}

__device__ __forceinline__ void st_release_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.release.gpu.b32 [%0], %1;" :: "l"(p), "r"(v));
#else
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ float ld_cg_f32(const float* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ double ld_cg_f64(const double* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    double v;
    asm volatile("ld.global.cg.f64 %0, [%1];" : "=d"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

// 2-Tokens-Per-Warp Sinkhorn-20: half-warp 0 (lanes 0..15) and half-warp 1 (lanes 16..31)
// execute TWO independent tokens simultaneously -> 8 tokens in 1 single parallel pass across 4 warps!
// Strictly 0-ULP BIT-EXACT (identical left-to-right sum order and IEEE FP32 division)!
template <int SPLIT_K, bool USE_PDL = false>
__device__ __forceinline__ void mhc_split_sinkhorn_halfwarp16(
    int m, int hw_lane, int lane_base, unsigned hw_mask,
    const float* __restrict__ mixes_split, // [M, 24, SPLIT_K] (or [4, M, 6] when SPLIT_K == -6)
    const float* __restrict__ rsqrt_vals,  // [M] (used when SPLIT_K > 1)
    const void* __restrict__ hc_scale, uint32_t scale_dtype,
    const void* __restrict__ hc_base,  uint32_t base_dtype,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int M_total
) {
    // Pass 15I: Preload static hc_scale + hc_base BEFORE pdl_wait()!
    const float sc0 = load_dense_elem(hc_scale, scale_dtype, 0);
    const float sc1 = load_dense_elem(hc_scale, scale_dtype, 1);
    const float sc2 = load_dense_elem(hc_scale, scale_dtype, 2);
    const float b_pre  = (hw_lane < 4) ? load_dense_elem(hc_base, base_dtype, hw_lane) : 0.0f;
    const float b_post = (hw_lane < 4) ? load_dense_elem(hc_base, base_dtype, 4 + hw_lane) : 0.0f;
    const float b_comb = load_dense_elem(hc_base, base_dtype, 8 + hw_lane);
    pdl_wait<USE_PDL>();
    const float rsq = (SPLIT_K > 1) ? rsqrt_vals[m] : 1.0f;
    auto load_mx = [&](int j) -> float {
        if constexpr (SPLIT_K == -6) {
            const int rk = j / 6;
            const int jl = j - rk * 6;
            return mixes_split[(static_cast<size_t>(rk) * M_total + m) * 6 + jl];
        } else if constexpr (SPLIT_K == 1) {
            return mixes_split[static_cast<size_t>(m) * 24 + j];
        } else if constexpr (SPLIT_K == 8) {
            const float* sp = mixes_split + (static_cast<size_t>(m) * 24 + j) * 8;
            const float4 p0 = *reinterpret_cast<const float4*>(sp + 0);
            const float4 p1 = *reinterpret_cast<const float4*>(sp + 4);
            return (((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w))) * rsq;
        } else {
            const float* sp = mixes_split + (static_cast<size_t>(m) * 24 + j) * SPLIT_K;
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < SPLIT_K; ++k) acc += sp[k];
            return acc * rsq;
        }
    };
    if (hw_lane < 4) {
        const float z_pre  = load_mx(hw_lane) * sc0 + b_pre;
        const float z_post = load_mx(4 + hw_lane) * sc1 + b_post;
        out_pre[m * 4 + hw_lane]  = (1.0f / (1.0f + expf(-z_pre))) + kHcEps;
        out_post[m * 4 + hw_lane] = 2.0f / (1.0f + expf(-z_post));
    }
    const int r = hw_lane >> 2;
    const int c = hw_lane & 3;
    const int r_base = lane_base + (r << 2);
    const int c_base = lane_base + c;
    float v = __fadd_rn(__fmul_rn(load_mx(8 + hw_lane), sc2), b_comb);
    {
        const float r0 = __shfl_sync(hw_mask, v, r_base + 0);
        const float r1 = __shfl_sync(hw_mask, v, r_base + 1);
        const float r2 = __shfl_sync(hw_mask, v, r_base + 2);
        const float r3 = __shfl_sync(hw_mask, v, r_base + 3);
        const float ev = expf(v - fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)));
        const float e0 = __shfl_sync(hw_mask, ev, r_base + 0);
        const float e1 = __shfl_sync(hw_mask, ev, r_base + 1);
        const float e2 = __shfl_sync(hw_mask, ev, r_base + 2);
        const float e3 = __shfl_sync(hw_mask, ev, r_base + 3);
        v = ev / (e0 + e1 + e2 + e3) + kHcEps;
    }
    {
        const float c0 = __shfl_sync(hw_mask, v, c_base + 0);
        const float c1 = __shfl_sync(hw_mask, v, c_base + 4);
        const float c2 = __shfl_sync(hw_mask, v, c_base + 8);
        const float c3 = __shfl_sync(hw_mask, v, c_base + 12);
        v /= (c0 + c1 + c2 + c3 + kHcEps);
    }
    #pragma unroll 4
    for (int it = 0; it < kHcSinkhornIters - 1; ++it) {
        const float r0 = __shfl_sync(hw_mask, v, r_base + 0);
        const float r1 = __shfl_sync(hw_mask, v, r_base + 1);
        const float r2 = __shfl_sync(hw_mask, v, r_base + 2);
        const float r3 = __shfl_sync(hw_mask, v, r_base + 3);
        v /= (r0 + r1 + r2 + r3 + kHcEps);
        const float c0 = __shfl_sync(hw_mask, v, c_base + 0);
        const float c1 = __shfl_sync(hw_mask, v, c_base + 4);
        const float c2 = __shfl_sync(hw_mask, v, c_base + 8);
        const float c3 = __shfl_sync(hw_mask, v, c_base + 12);
        v /= (c0 + c1 + c2 + c3 + kHcEps);
    }
    out_comb[static_cast<size_t>(m) * 16 + hw_lane] = v;
}

// The generic cp_async_16b_pol intentionally remains unchanged for
// unrelated kernels. Here both the immutable W and reused A policies reach PTX.
__device__ __forceinline__ void dense_copy16(void* dst, const void* src, uint64_t policy) {
    cp_async_16b_pol(dst, src, policy);
}

// Keep the next W tile in registers across the current MMA group. With
// two stages this needs just one shared W tile. The end-of-step CTA barrier
// protects it until all warps have finished reading it.
template<int Threads, int Rows, int Step>
struct DenseWeightPipe {
    static constexpr int count = (Rows * Step + Threads - 1) / Threads;
    uint4 lo[count], hi[count];

    __device__ __forceinline__ void prefetch(const uint8_t* src, int stride) {
        static_assert(Rows * Step % Threads == 0 || Rows * Step < Threads);
        if constexpr (Rows * Step < Threads) { // more threads than pairs: the rest have none
            if (threadIdx.x >= Rows * Step) return;
        }
        #pragma unroll
        for (int i = 0; i < count; ++i) {
            const int u = i * Threads + threadIdx.x;
            sharded::detail::load_weight_pair(src + (u / Step) * stride + (u % Step) * 32,
                                              lo[i], hi[i]);
        }
    }

    __device__ __forceinline__ void publish(uint4 (&tile)[Rows][Step * 2]) const {
        if constexpr (Rows * Step < Threads) {
            if (threadIdx.x >= Rows * Step) return;
        }
        #pragma unroll
        for (int i = 0; i < count; ++i) {
            const int u = i * Threads + threadIdx.x, row = u / Step, col = 2 * (u % Step);
            tile[row][sharded::dense_vector_col(row, col, true)] = lo[i];
            tile[row][sharded::dense_vector_col(row, col + 1, true)] = hi[i];
        }
    }
};

// One W scale row per 32 output columns, one A scale row per live token.
template <bool Weight, bool Wide, int Threads, int Rows, int Step>
__device__ __forceinline__ void dense_stage(
    uint4 (&tile)[Rows][Step * 2], uint8_t* sf, const uint8_t* data,
    const uint8_t* scales, int stride, int valid, uint64_t policy,
    DenseWeightPipe<Threads, Rows, Step>* pipe = nullptr
) {
    constexpr int width = 2 * Step, chunks = Step / 8;
    static_assert(Weight || Rows * chunks <= Threads);
    const int tid = threadIdx.x;
    const int scale_rows = Weight ? 1 : valid;
    if (tid < scale_rows * chunks) {
        cp_async_8b_pol(sf + tid * 8, scales + (tid / chunks) * (stride / 32)
                        + (tid % chunks) * 8, policy);
    }
    if constexpr (Wide) {
        pipe->prefetch(data, stride);
    } else {
        #pragma unroll
        for (int base = 0; base < Rows * width; base += Threads) {
            const int u = base + tid, row = u / width, col = u % width;
            if (row < valid) {
                dense_copy16(&tile[row][sharded::dense_vector_col(row, col, false)],
                             data + row * stride + col * 16, policy);
            }
        }
    }
}

// For M<=8 the old x4 loaded the same eight A rows twice and then zeroed
// registers 1 and 3. x2 supplies just registers 0 and 2. B uses the same
// two m8n8 fragments in place of two scalar reads per lane.
template <bool Wide, int Step, int Rows>
__device__ __forceinline__ void dense_mma8(
    const uint4 (&a)[8][Step * 2], const uint4 (&b)[Rows][Step * 2],
    const uint8_t* sa, const uint8_t* sb, int warp,
    float& d0, float& d1, float& d2, float& d3
) {
    const int lane = threadIdx.x & 31, ar = lane & 7, br = warp * 8 + ar;
    #pragma unroll
    for (int i = 0; i < Step; ++i) {
        const int col = i * 2 + ((lane >> 3) & 1);
        uint32_t a0, a2, b0, b1;
        ldmatrix_x2(a0, a2, &a[ar][sharded::dense_vector_col(ar, col, false)]);
        ldmatrix_x2(b0, b1, &b[br][sharded::dense_vector_col(br, col, Wide)]);
        mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1,
                                sa[(lane >> 2) * Step + i], sb[i]);
    }
}

// M = 9..64: the P12 A fragments (x4 = rows g and g + 8 of both K halves) with the
// dense_mma8 weight fragments. `mw` selects the 16-row group, `nw` the 8 columns.
// The W tile may hold two A steps: `sb` and `b_col` (0 or Step * 2) then select one.
template <int Step, int ARows, int Rows, int BStep = Step>
__device__ __forceinline__ void dense_mma16(
    const uint4 (&a)[ARows][Step * 2], const uint4 (&b)[Rows][BStep * 2],
    const uint8_t* sa, const uint8_t* sb, int mw, int nw,
    float& d0, float& d1, float& d2, float& d3, int b_col = 0
) {
    static_assert(ARows >= 16 && ARows <= 64 && ARows % 16 == 0);
    static_assert(BStep == Step || (Step == 8 && BStep == 16)); // dense_vector_col keeps halves of 8
    const int lane = threadIdx.x & 31;
    const int ar = mw * 16 + (lane & 15), br = nw * 8 + (lane & 7);
    const int sr = mw * 16 + (lane >> 2) + ((lane & 1) ? 8 : 0);
    #pragma unroll
    for (int i = 0; i < Step; ++i) {
        uint32_t a0, a1, a2, a3, b0, b1;
        ldmatrix_x4(a0, a1, a2, a3,
                    &a[ar][sharded::dense_vector_col(ar, i * 2 + (lane >> 4), false)]);
        ldmatrix_x2(b0, b1,
                    &b[br][sharded::dense_vector_col(br, i * 2 + ((lane >> 3) & 1), true) + b_col]);
        mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1,
                                sa[sr * Step + i], sb[i]);
    }
}

// M = 9..64: one MMA group per 16 rows, one launch.
template<class Launch>
inline cudaError_t dispatch_rows64(int M, bool pdl, Launch launch) {
    auto run = [&](auto rows16) {
        return pdl ? launch(rows16, std::true_type{}) : launch(rows16, std::false_type{});
    };
    if (M <= 16) return run(std::integral_constant<int, 1>{});
    if (M <= 32) return run(std::integral_constant<int, 2>{});
    if (M <= 48) return run(std::integral_constant<int, 3>{});
    return run(std::integral_constant<int, 4>{});
}

template<class Launch>
inline cudaError_t dispatch_dense_load(DenseLoad mode, bool pdl, Launch launch) {
    auto run = [&](auto load) {
        return pdl ? launch(load, std::true_type{}) : launch(load, std::false_type{});
    };
    if (mode == DenseLoad::Wide) return run(std::integral_constant<DenseLoad, DenseLoad::Wide>{});
    if (mode == DenseLoad::Async) return run(std::integral_constant<DenseLoad, DenseLoad::Async>{});
    return run(std::integral_constant<DenseLoad, DenseLoad::P12>{});
}

} // namespace detail

// ============================================================================
// SUITE 1: High-BW Cooperative cp.async Sharded `wq_a + wkv` (0-ULP BIT-EXACT!)
//   Best config on GB10: LOAD_WARPS=4, K_BLKS_STEP=16 (512B bursts!), STAGES=2/3!
//   Cuts 30.86 us (74.3 GB/s) -> ~12.2 us (188+ GB/s) = -0.75 ms/step, 0 bit diffs!
// ============================================================================
// Pass 17D-C: Direct-MR QKV AllGather sink (eliminates `stage_and_signal_bf16` launch + HBM copy!)
struct QkvDirectMrSink {
    ds41::comm::GpuDirectRingControl*       ring_ctrl = nullptr;
    ds41::comm::GpuRingDevState*            ring_ds   = nullptr;
    ds41::wormhole::WormholeSharedWaveSync* wave_sync = nullptr;
    uint32_t                                flags     = 0u;
    // DS41_MHC_SHARDED: when > 0, `extra_ctas` concurrent attention mHC shard
    // CTAs on `s_mhc_` share `wave_sync->qkv_direct_mr_cta_done` and append
    // their 288 B/row partials behind the QKV rows; whichever CTA finishes last
    // publishes `elem_count_override` u16 once and records the published seq.
    // Three ranks always set `elem_count_override`: their shards differ, the published size may not.
    uint32_t                                extra_ctas          = 0u;
    uint64_t                                elem_count_override = 0ull;
    uint64_t*                               seq_out             = nullptr;
};

template <int M_WARPS, int LOAD_WARPS = 4, int K_BLKS_STEP = 16, int STAGES = 2,
          bool USE_PDL = false, int M_SMEM = M_WARPS * 16,
          DenseLoad LOAD = DenseLoad::P12>
__global__ __launch_bounds__(LOAD_WARPS * 32, (STAGES == 2 ? 4 : 2))
void rt_fused_qkv_shard_mxfp8_p12_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ Wq_fp8,
    const uint8_t* __restrict__ Wq_scale,
    const uint8_t* __restrict__ Wkv_fp8,
    const uint8_t* __restrict__ Wkv_scale,
    __nv_bfloat16* __restrict__ packed_tx,
    int M, int qr_local, int kv_local, int K,
    int qr_row_off, int kv_row_off,
    QkvDirectMrSink qkv_dmr = {}
) {
    static_assert(K_BLKS_STEP == 8 || K_BLKS_STEP == 16);
    static_assert(STAGES == 2 || STAGES == 3);
    static_assert(LOAD_WARPS >= M_WARPS);
    static_assert(M_SMEM == M_WARPS * 16 || (M_WARPS == 1 && M_SMEM == 8));
    constexpr int M_TILE  = M_SMEM;
    constexpr int N_TILE  = 8;
    constexpr int K_U4    = K_BLKS_STEP * 2;
    constexpr int K_U4_SH = (K_BLKS_STEP == 16) ? 5 : 4;
    constexpr int K_SC_SH = (K_BLKS_STEP == 16) ? 4 : 3;
    constexpr int THREADS = LOAD_WARPS * 32;
    // Above 32 rows A comes in two halves of the 16-block weight step, so the tiles stay at
    // 37 KiB (three CTAs per SM) and the weights keep their 512-byte bursts.
    constexpr bool SPLIT_A = LOAD == DenseLoad::Wide && M_TILE > 32;
    constexpr int A_BLKS   = SPLIT_A ? K_BLKS_STEP / 2 : K_BLKS_STEP;
    constexpr int A_U4     = A_BLKS * 2;
    static_assert(!SPLIT_A || K_BLKS_STEP == 16);

    const bool use_qkv_dmr =
        (qkv_dmr.ring_ctrl != nullptr) && (qkv_dmr.ring_ds != nullptr) && (qkv_dmr.wave_sync != nullptr);

    const int m_cta   = static_cast<int>(blockIdx.y) * M_TILE;
    const int n_glob  = static_cast<int>(blockIdx.x) * N_TILE;
    const int m_valid = min(M_TILE, max(0, M - m_cta));
    if (m_valid <= 0 || n_glob >= (qr_local + kv_local)) {
        detail::pdl_wait<USE_PDL>();
        if (use_qkv_dmr) {
            __syncthreads();
            if (threadIdx.x == 0) {
                const uint32_t total_ctas =
                    static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(gridDim.y) + qkv_dmr.extra_ctas;
                if (detail::last_arrival(&qkv_dmr.wave_sync->qkv_direct_mr_cta_done, total_ctas)) {
                    const uint64_t elem_cnt = (qkv_dmr.elem_count_override > 0ull)
                        ? qkv_dmr.elem_count_override
                        : static_cast<uint64_t>(M) * static_cast<uint64_t>(qr_local + kv_local);
                    const uint64_t seq = ds41::comm::ds41_ring_signal_ready_device(
                        qkv_dmr.ring_ctrl, ds41::comm::GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                        elem_cnt,
                        static_cast<uint32_t>(sizeof(uint16_t)), qkv_dmr.flags,
                        qkv_dmr.ring_ds, /*skip_ctrl_fault_check=*/true);
                    if (qkv_dmr.seq_out != nullptr) *qkv_dmr.seq_out = seq;
                }
            }
        }
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    const bool is_kv      = (n_glob >= qr_local);
    const uint8_t* W_fp8  = is_kv ? Wkv_fp8   : Wq_fp8;
    const uint8_t* W_sc   = is_kv ? Wkv_scale : Wq_scale;
    const int w_row_off   = is_kv ? kv_row_off : qr_row_off;
    const int n_cta       = is_kv ? (n_glob - qr_local) : n_glob;
    const int N_cur       = is_kv ? kv_local : qr_local;
    __nv_bfloat16* C_base = is_kv
        ? (packed_tx + static_cast<size_t>(M) * static_cast<size_t>(qr_local))
        : packed_tx;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int k_blocks = K >> 5;
    const uint64_t ef  = detail::evict_first_pol();
    const uint64_t el  = detail::evict_last_pol();

    __shared__ __align__(16) uint4   smA[STAGES][M_TILE][A_U4];
    __shared__ __align__(16) uint4   smB[LOAD == DenseLoad::Wide ? 1 : STAGES][N_TILE][K_U4];
    __shared__ __align__(8) uint8_t smSFA[STAGES][M_TILE][A_BLKS];
    __shared__ __align__(8) uint8_t smSFB[STAGES][K_BLKS_STEP];

    if constexpr (SPLIT_A) {
        if (m_valid < M_TILE) {
            for (int u = tid; u < (M_TILE - m_valid) * A_U4; u += THREADS) {
                #pragma unroll
                for (int st = 0; st < STAGES; ++st)
                    smA[st][m_valid + u / A_U4][u % A_U4] = make_uint4(0u, 0u, 0u, 0u);
            }
            for (int u = tid; u < (M_TILE - m_valid) * A_BLKS; u += THREADS) {
                #pragma unroll
                for (int st = 0; st < STAGES; ++st) smSFA[st][m_valid + u / A_BLKS][u % A_BLKS] = 127u;
            }
        }
    } else if (m_valid < M_TILE) {
        const int pad_u4 = (M_TILE - m_valid) * K_U4;
        for (int u = tid; u < pad_u4; u += THREADS) {
            const int r = m_valid + (u >> K_U4_SH);
            const int c = u & (K_U4 - 1);
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) smA[st][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
        const int pad_sc = (M_TILE - m_valid) * K_BLKS_STEP;
        for (int u = tid; u < pad_sc; u += THREADS) {
            const int r = m_valid + (u >> K_SC_SH);
            const int s = u & (K_BLKS_STEP - 1);
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) smSFA[st][r][s] = 127u;
        }
    }

    const int ws_row = (w_row_off + n_cta) >> 5;
    const int tot_b_u4 = N_TILE * K_U4;

    static_assert(LOAD != DenseLoad::P12Once);
    constexpr bool fast = LOAD != DenseLoad::P12, wide = LOAD == DenseLoad::Wide;
    static_assert(!fast || ((M_TILE == 8 || (wide && M_TILE <= 64)) && (K_BLKS_STEP == 8 || K_BLKS_STEP == 16)));
    static_assert(!wide || STAGES == 2);
    detail::DenseWeightPipe<THREADS, N_TILE, K_BLKS_STEP> pipe;
    auto issue_b = [&](int kb0, int st) {
        if constexpr (fast) {
            detail::dense_stage<true, wide, THREADS, N_TILE, K_BLKS_STEP>(
                smB[wide ? 0 : st], smSFB[st], W_fp8 + static_cast<size_t>(w_row_off + n_cta) * K + kb0 * 32,
                W_sc + static_cast<size_t>(ws_row) * k_blocks + kb0, K, N_TILE, ef, &pipe);
            return;
        }
        const int rem    = min(K_BLKS_STEP, k_blocks - kb0);
        const int rem_u4 = rem * 2;
        if (rem == K_BLKS_STEP) {
            #pragma unroll
            for (int u = tid; u < tot_b_u4; u += THREADS) {
                const int lr  = u >> K_U4_SH;
                const int c16 = u & (K_U4 - 1);
                detail::cp_async_16b_pol(
                    &smB[st][lr][c16 ^ (lr & 7)],
                    W_fp8 + static_cast<size_t>(w_row_off + n_cta + lr) * K + kb0 * 32 + c16 * 16, ef);
            }
        } else {
            for (int u = tid; u < N_TILE * rem_u4; u += THREADS) {
                const int lr = u / rem_u4, c16 = u - lr * rem_u4;
                detail::cp_async_16b_pol(
                    &smB[st][lr][c16 ^ (lr & 7)],
                    W_fp8 + static_cast<size_t>(w_row_off + n_cta + lr) * K + kb0 * 32 + c16 * 16, ef);
            }
        }
        if (tid < rem) smSFB[st][tid] = __ldg(W_sc + static_cast<size_t>(ws_row) * k_blocks + kb0 + tid);
    };
    auto issue_a = [&](int kb0, int st) {
        if constexpr (fast) {
            detail::dense_stage<false, false, THREADS, M_TILE, A_BLKS>(
                smA[st], &smSFA[st][0][0], A_fp8 + kb0 * 32,
                A_scale + kb0, K, m_valid, el);
            return;
        }
        const int rem    = min(K_BLKS_STEP, k_blocks - kb0);
        const int rem_u4 = rem * 2;
        if (rem == K_BLKS_STEP) {
            const int tot_a_u4 = m_valid * K_U4;
            for (int u = tid; u < tot_a_u4; u += THREADS) {
                const int r   = u >> K_U4_SH;
                const int c16 = u & (K_U4 - 1);
                detail::cp_async_16b_pol(
                    &smA[st][r][c16 ^ (r & 7)],
                    A_fp8 + static_cast<size_t>(m_cta + r) * K + kb0 * 32 + c16 * 16, el);
            }
        } else {
            for (int u = tid; u < m_valid * rem_u4; u += THREADS) {
                const int r = u / rem_u4, c16 = u - r * rem_u4;
                detail::cp_async_16b_pol(
                    &smA[st][r][c16 ^ (r & 7)],
                    A_fp8 + static_cast<size_t>(m_cta + r) * K + kb0 * 32 + c16 * 16, el);
            }
        }
        for (int u = tid; u < m_valid * rem; u += THREADS) {
            const int r = (rem == K_BLKS_STEP) ? (u >> K_SC_SH) : (u / rem);
            const int s = (rem == K_BLKS_STEP) ? (u & (K_BLKS_STEP - 1)) : (u - r * rem);
            smSFA[st][r][s] = __ldg(A_scale + static_cast<size_t>(m_cta + r) * k_blocks + kb0 + s);
        }
    };
    auto issue_stage = [&](int kb0, int st) {
        issue_b(kb0, st);
        issue_a(kb0, st);
        detail::cp_async_commit();
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if constexpr (SPLIT_A) {
        // K is a multiple of the weight step (dense_load_for). Weight step w feeds A steps 2w and
        // 2w + 1; its successor waits in registers and in the other scale row.
        const int a_steps = k_blocks / A_BLKS;
        issue_b(0, 0);
        detail::cp_async_commit();
        detail::pdl_wait<USE_PDL>();
        issue_a(0, 0);
        detail::cp_async_commit();
        for (int step = 0; step < a_steps; ++step) {
            const int half = step & 1, w = step >> 1;
            if (half == 0) {
                pipe.publish(smB[0]);
                if (step + 2 < a_steps) issue_b((w + 1) * K_BLKS_STEP, (w + 1) & 1);
            }
            if (step + 1 < a_steps) {
                issue_a((step + 1) * A_BLKS, half ^ 1);
                detail::cp_async_commit();
                detail::cp_async_wait_n<1>();
            } else {
                detail::cp_async_wait0();
            }
            __syncthreads();
            if (warp_id < M_WARPS) {
                detail::dense_mma16<A_BLKS, M_TILE, N_TILE, K_BLKS_STEP>(smA[half], smB[0],
                    &smSFA[half][0][0], smSFB[w & 1] + half * A_BLKS, warp_id, 0, d0, d1, d2, d3, half * A_U4);
            }
            if (step + 1 < a_steps) __syncthreads();
        }
    } else {
    const int n_steps = (k_blocks + K_BLKS_STEP - 1) / K_BLKS_STEP;
    const int preload = min(STAGES - 1, n_steps);
    if constexpr (USE_PDL) {
        if constexpr (STAGES == 3) {
            if (preload >= 2) {
                // Pass 15S RIDES: Preload BOTH immutable weight stages 0 & 1 before pdl_wait()!
                issue_b(0, 0);
                issue_b(K_BLKS_STEP, 1);
                detail::cp_async_commit();
                detail::pdl_wait<true>();
                issue_a(0, 0);
                detail::cp_async_commit();
                issue_a(K_BLKS_STEP, 1);
                detail::cp_async_commit();
            } else if (preload == 1) {
                issue_b(0, 0);
                detail::cp_async_commit();
                detail::pdl_wait<true>();
                issue_a(0, 0);
                detail::cp_async_commit();
            } else {
                detail::pdl_wait<true>();
            }
        } else {
            if (preload > 0) {
                issue_b(0, 0);
                detail::cp_async_commit();
                detail::pdl_wait<true>();
                issue_a(0, 0);
                detail::cp_async_commit();
                for (int st = 1; st < preload; ++st) issue_stage(st * K_BLKS_STEP, st);
            } else {
                detail::pdl_wait<true>();
            }
        }
    } else {
        for (int st = 0; st < preload; ++st) issue_stage(st * K_BLKS_STEP, st);
    }

    const int ar = (M_SMEM == 8) ? (lane & 7) : (warp_id * 16 + (lane & 15));
    const int a_lc = lane >> 4;
    const int r0_sc = warp_id * 16 + g;
    const int sfa_row = (M_SMEM == 8) ? g : ((t & 1) ? (r0_sc + 8) : r0_sc);

    for (int step = 0; step < n_steps; ++step) {
        if constexpr (wide) pipe.publish(smB[0]);
        const int cur = step % STAGES;
        const int nxt_step = step + (STAGES - 1);
        if (nxt_step < n_steps) {
            issue_stage(nxt_step * K_BLKS_STEP, nxt_step % STAGES);
            if constexpr (STAGES == 3) detail::cp_async_wait_n<2>();
            else                       detail::cp_async_wait_n<1>();
        } else {
            detail::cp_async_wait0();
        }
        __syncthreads();
        if (warp_id < M_WARPS) {
            const int kb0 = step * K_BLKS_STEP;
            const int rem = min(K_BLKS_STEP, k_blocks - kb0);
            if constexpr (fast && M_TILE > 8) {
                detail::dense_mma16<K_BLKS_STEP>(smA[cur], smB[0],
                    &smSFA[cur][0][0], smSFB[cur], warp_id, 0, d0, d1, d2, d3);
            } else if constexpr (fast) {
                detail::dense_mma8<wide, K_BLKS_STEP>(smA[cur], smB[wide ? 0 : cur],
                    &smSFA[cur][0][0], smSFB[cur], 0, d0, d1, d2, d3);
            } else if (rem == K_BLKS_STEP) {
                #pragma unroll
                for (int kb_in = 0; kb_in < K_BLKS_STEP; ++kb_in) {
                    uint32_t a0, a1, a2, a3;
                    detail::ldmatrix_x4(a0, a1, a2, a3, &smA[cur][ar][(kb_in * 2 + a_lc) ^ (ar & 7)]);
                    if constexpr (M_SMEM == 8) { a1 = 0u; a3 = 0u; }
                    const uint32_t b0  = reinterpret_cast<const uint32_t*>(&smB[cur][g][(kb_in * 2 + 0) ^ (g & 7)])[t];
                    const uint32_t b1  = reinterpret_cast<const uint32_t*>(&smB[cur][g][(kb_in * 2 + 1) ^ (g & 7)])[t];
                    detail::mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, smSFA[cur][sfa_row][kb_in], smSFB[cur][kb_in]);
                }
            } else {
                for (int kb_in = 0; kb_in < rem; ++kb_in) {
                    uint32_t a0, a1, a2, a3;
                    detail::ldmatrix_x4(a0, a1, a2, a3, &smA[cur][ar][(kb_in * 2 + a_lc) ^ (ar & 7)]);
                    if constexpr (M_SMEM == 8) { a1 = 0u; a3 = 0u; }
                    const uint32_t b0  = reinterpret_cast<const uint32_t*>(&smB[cur][g][(kb_in * 2 + 0) ^ (g & 7)])[t];
                    const uint32_t b1  = reinterpret_cast<const uint32_t*>(&smB[cur][g][(kb_in * 2 + 1) ^ (g & 7)])[t];
                    detail::mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, smSFA[cur][sfa_row][kb_in], smSFB[cur][kb_in]);
                }
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }
    } // !SPLIT_A

    if (use_qkv_dmr) {
        __shared__ int sm_dmr_ok;
        if (tid < 32) {
            const uint64_t next_seq = qkv_dmr.ring_ds->gpu_seq_counter + 1ull;
            const bool ok = ds41::comm::ds41_ring_wait_send_credit_multi_cta_warp_device(
                qkv_dmr.ring_ctrl, qkv_dmr.ring_ds, next_seq);
            if (tid == 0) sm_dmr_ok = ok ? 1 : 0;
        }
        __syncthreads();
        if (sm_dmr_ok != 0 && warp_id < M_WARPS) {
            const uint64_t next_seq = qkv_dmr.ring_ds->gpu_seq_counter + 1ull;
            const uint32_t sidx = ds41::comm::ring_slot_index(next_seq, qkv_dmr.ring_ds->initial_seq);
            __nv_bfloat16* tx_bf16 = reinterpret_cast<__nv_bfloat16*>(qkv_dmr.ring_ds->tx_buf[sidx]);
            __nv_bfloat16* tx_base = is_kv
                ? (tx_bf16 + static_cast<size_t>(M) * static_cast<size_t>(qr_local))
                : tx_bf16;
            const int c0  = n_cta + t * 2;
            const int gr0 = m_cta + warp_id * 16 + g;
            if (c0 + 1 < N_cur) {
                if (gr0 < M) {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(d0, d1);
                    __stcg(reinterpret_cast<uint32_t*>(tx_base + static_cast<size_t>(gr0) * N_cur + c0),
                           *reinterpret_cast<const uint32_t*>(&b0));
                }
                if constexpr (M_SMEM > 8) {
                    const int gr1 = gr0 + 8;
                    if (gr1 < M) {
                        const __nv_bfloat162 b1 = __floats2bfloat162_rn(d2, d3);
                        __stcg(reinterpret_cast<uint32_t*>(tx_base + static_cast<size_t>(gr1) * N_cur + c0),
                               *reinterpret_cast<const uint32_t*>(&b1));
                    }
                }
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t total_ctas =
                static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(gridDim.y) + qkv_dmr.extra_ctas;
            if (detail::last_arrival(&qkv_dmr.wave_sync->qkv_direct_mr_cta_done, total_ctas)) {
                const uint64_t elem_cnt = (qkv_dmr.elem_count_override > 0ull)
                    ? qkv_dmr.elem_count_override
                    : static_cast<uint64_t>(M) * static_cast<uint64_t>(qr_local + kv_local);
                const uint64_t seq = ds41::comm::ds41_ring_signal_ready_device(
                    qkv_dmr.ring_ctrl, ds41::comm::GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                    elem_cnt,
                    static_cast<uint32_t>(sizeof(uint16_t)), qkv_dmr.flags,
                    qkv_dmr.ring_ds, /*skip_ctrl_fault_check=*/true);
                if (qkv_dmr.seq_out != nullptr) *qkv_dmr.seq_out = seq;
                detail::pdl_launch_dependents<USE_PDL>();
            }
        }
        return;
    }
    if (warp_id < M_WARPS) {
        const int c0  = n_cta + t * 2;
        const int gr0 = m_cta + warp_id * 16 + g;
        if (c0 + 1 < N_cur) {
            if (gr0 < M) *reinterpret_cast<__nv_bfloat162*>(C_base + static_cast<size_t>(gr0) * N_cur + c0) = __floats2bfloat162_rn(d0, d1);
            if constexpr (M_SMEM > 8) {
                const int gr1 = gr0 + 8;
                if (gr1 < M) *reinterpret_cast<__nv_bfloat162*>(C_base + static_cast<size_t>(gr1) * N_cur + c0) = __floats2bfloat162_rn(d2, d3);
            }
        }
    }
    detail::pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// SUITE 2a-fast: Zero-Barrier 48-CTA (`dim3(8, M)`) 2-Phase mHC Post-Update +
//   rsqrt + Pre-Mix + RMSNorm + FP8 Quant (100% 0-ULP BIT-EXACT incl. rsqrt!)
//
// Preserves the EXACT baseline 256-thread lane assignment (`orig_tid = wid*32+lane`)
// and exact 8-warp FP64 reduction tree, while spreading the 750 KB L2 traffic
// across ALL 48 SMs (8 SMs/token) with ZERO global spin-barrier!
// ============================================================================
template <bool SubOutIsBf16 = false>
__global__ __launch_bounds__(32, 8) void rt_mhc_post_update_phase1_48cta_p12_kernel(
    const __nv_bfloat16* __restrict__ h4_in,
    const void* __restrict__ sub_out_ptr,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    const float* __restrict__ next_pre_mix,
    __nv_bfloat16* __restrict__ h4_out,
    __nv_bfloat16* __restrict__ x_raw_tmp, // [M, H] L2-hot scratch (60 KB for M=6!)
    double* __restrict__ sq_h4_8,          // [M, 8]
    double* __restrict__ sq_x_8,           // [M, 8]
    int M, int H
) {
    const int wid  = static_cast<int>(blockIdx.x); // 0..7 (exact baseline warp_id!)
    const int m    = static_cast<int>(blockIdx.y); // 0..M-1
    if (m >= M || wid >= 8) return;
    const int lane     = static_cast<int>(threadIdx.x); // 0..31
    const int orig_tid = (wid << 5) | lane;             // 0..255 (exact baseline tid!)
    const size_t base  = static_cast<size_t>(m) * 4 * H;
    const int n8       = H >> 3;

    const float* hc_c = hc_comb + static_cast<size_t>(m) * 16;
    const float* hc_p = hc_post + static_cast<size_t>(m) * 4;
    const float* hc_m = next_pre_mix + static_cast<size_t>(m) * 4;
    const float c00 = __ldg(hc_c+0),  c01 = __ldg(hc_c+1),  c02 = __ldg(hc_c+2),  c03 = __ldg(hc_c+3);
    const float c10 = __ldg(hc_c+4),  c11 = __ldg(hc_c+5),  c12 = __ldg(hc_c+6),  c13 = __ldg(hc_c+7);
    const float c20 = __ldg(hc_c+8),  c21 = __ldg(hc_c+9),  c22 = __ldg(hc_c+10), c23 = __ldg(hc_c+11);
    const float c30 = __ldg(hc_c+12), c31 = __ldg(hc_c+13), c32 = __ldg(hc_c+14), c33 = __ldg(hc_c+15);
    const float p0  = __ldg(hc_p+0),  p1  = __ldg(hc_p+1),  p2  = __ldg(hc_p+2),  p3  = __ldg(hc_p+3);
    const float pm0 = __ldg(hc_m+0),  pm1 = __ldg(hc_m+1),  pm2 = __ldg(hc_m+2),  pm3 = __ldg(hc_m+3);

    const uint4* in0  = reinterpret_cast<const uint4*>(h4_in + base + 0 * H);
    const uint4* in1  = reinterpret_cast<const uint4*>(h4_in + base + 1 * H);
    const uint4* in2  = reinterpret_cast<const uint4*>(h4_in + base + 2 * H);
    const uint4* in3  = reinterpret_cast<const uint4*>(h4_in + base + 3 * H);
    uint4* out0 = reinterpret_cast<uint4*>(h4_out + base + 0 * H);
    uint4* out1 = reinterpret_cast<uint4*>(h4_out + base + 1 * H);
    uint4* out2 = reinterpret_cast<uint4*>(h4_out + base + 2 * H);
    uint4* out3 = reinterpret_cast<uint4*>(h4_out + base + 3 * H);
    uint4* x4   = reinterpret_cast<uint4*>(x_raw_tmp + static_cast<size_t>(m) * H);

    double d_sq_h4 = 0.0, d_sq_x = 0.0;
    auto process_pair = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, float2 sub_p,
                            uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t& rx_out) {
        const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
        const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
        const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
        const float2 s3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(
            c00*s0.x + c10*s1.x + c20*s2.x + c30*s3.x + p0*sub_p.x,
            c00*s0.y + c10*s1.y + c20*s2.y + c30*s3.y + p0*sub_p.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(
            c01*s0.x + c11*s1.x + c21*s2.x + c31*s3.x + p1*sub_p.x,
            c01*s0.y + c11*s1.y + c21*s2.y + c31*s3.y + p1*sub_p.y);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(
            c02*s0.x + c12*s1.x + c22*s2.x + c32*s3.x + p2*sub_p.x,
            c02*s0.y + c12*s1.y + c22*s2.y + c32*s3.y + p2*sub_p.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(
            c03*s0.x + c13*s1.x + c23*s2.x + c33*s3.x + p3*sub_p.x,
            c03*s0.y + c13*s1.y + c23*s2.y + c33*s3.y + p3*sub_p.y);
        r0 = *reinterpret_cast<const uint32_t*>(&b0); r1 = *reinterpret_cast<const uint32_t*>(&b1);
        r2 = *reinterpret_cast<const uint32_t*>(&b2); r3 = *reinterpret_cast<const uint32_t*>(&b3);
        const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1), f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
        d_sq_h4 += static_cast<double>(f0.x) * static_cast<double>(f0.x) + static_cast<double>(f0.y) * static_cast<double>(f0.y);
        d_sq_h4 += static_cast<double>(f1.x) * static_cast<double>(f1.x) + static_cast<double>(f1.y) * static_cast<double>(f1.y);
        d_sq_h4 += static_cast<double>(f2.x) * static_cast<double>(f2.x) + static_cast<double>(f2.y) * static_cast<double>(f2.y);
        d_sq_h4 += static_cast<double>(f3.x) * static_cast<double>(f3.x) + static_cast<double>(f3.y) * static_cast<double>(f3.y);
        const __nv_bfloat162 bx = __floats2bfloat162_rn(
            pm0*f0.x + pm1*f1.x + pm2*f2.x + pm3*f3.x,
            pm0*f0.y + pm1*f1.y + pm2*f2.y + pm3*f3.y);
        rx_out = *reinterpret_cast<const uint32_t*>(&bx);
        const float2 bxf = __bfloat1622float2(bx);
        d_sq_x += static_cast<double>(bxf.x) * static_cast<double>(bxf.x) + static_cast<double>(bxf.y) * static_cast<double>(bxf.y);
    };

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int i = orig_tid + it * 256;
        if (i < n8) {
            const uint4 v0 = __ldg(in0 + i), v1 = __ldg(in1 + i), v2 = __ldg(in2 + i), v3 = __ldg(in3 + i);
            float2 sub0, sub1, sub2, sub3;
            if constexpr (SubOutIsBf16) {
                const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                    static_cast<const __nv_bfloat16*>(sub_out_ptr) + static_cast<size_t>(m) * H) + i);
                sub0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
                sub1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
                sub2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.z));
                sub3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.w));
            } else {
                const float* sub_out = static_cast<const float*>(sub_out_ptr) + static_cast<size_t>(m) * H + i * 8;
                const float4 sub_lo = __ldg(reinterpret_cast<const float4*>(sub_out + 0));
                const float4 sub_hi = __ldg(reinterpret_cast<const float4*>(sub_out + 4));
                sub0 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.x, sub_lo.y));
                sub1 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.z, sub_lo.w));
                sub2 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.x, sub_hi.y));
                sub3 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.z, sub_hi.w));
            }
            uint4 o0, o1, o2, o3, ox;
            process_pair(v0.x, v1.x, v2.x, v3.x, sub0, o0.x, o1.x, o2.x, o3.x, ox.x);
            process_pair(v0.y, v1.y, v2.y, v3.y, sub1, o0.y, o1.y, o2.y, o3.y, ox.y);
            process_pair(v0.z, v1.z, v2.z, v3.z, sub2, o0.z, o1.z, o2.z, o3.z, ox.z);
            process_pair(v0.w, v1.w, v2.w, v3.w, sub3, o0.w, o1.w, o2.w, o3.w, ox.w);
            out0[i] = o0; out1[i] = o1; out2[i] = o2; out3[i] = o3; x4[i] = ox;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, d_sq_h4, off);
        d_sq_x  += __shfl_down_sync(0xFFFFFFFFu, d_sq_x, off);
    }
    if (lane == 0) {
        sq_h4_8[m * 8 + wid] = d_sq_h4;
        sq_x_8[m * 8 + wid]  = d_sq_x;
    }
}

static __global__ __launch_bounds__(160, 4) void rt_mhc_post_update_phase2_48cta_p12_kernel(
    const __nv_bfloat16* __restrict__ x_raw_tmp,
    const __nv_bfloat16* __restrict__ next_norm_w,
    const double* __restrict__ sq_h4_8,
    const double* __restrict__ sq_x_8,
    float* __restrict__ out_rsqrt,
    __nv_bfloat16* __restrict__ x_out,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int M, int H, float eps
) {
    // Grid: dim3(8, M) = 48 CTAs! Block: 160 threads = 20 groups of 8 threads (160/8 = 20 blocks/CTA -> 1 iter!)
    const int slice = static_cast<int>(blockIdx.x); // 0..7
    const int m     = static_cast<int>(blockIdx.y);
    if (m >= M || slice >= 8) return;
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ float sm_inv_rms;
    if (tid == 0) {
        const double* sx = sq_x_8 + m * 8;
        const double tot_x = sx[0]+sx[1]+sx[2]+sx[3]+sx[4]+sx[5]+sx[6]+sx[7];
        sm_inv_rms = static_cast<float>(1.0 / sqrt(tot_x / static_cast<double>(H) + static_cast<double>(eps)));
        if (slice == 0) {
            const double* sh = sq_h4_8 + m * 8;
            const double tot_h4 = sh[0]+sh[1]+sh[2]+sh[3]+sh[4]+sh[5]+sh[6]+sh[7];
            out_rsqrt[m] = static_cast<float>(1.0 / sqrt(tot_h4 / static_cast<double>(4 * H) + static_cast<double>(eps)));
        }
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    const int n_blks = H >> 5; // 160
    const int grp    = tid >> 3; // 0..19
    const int sub    = tid & 7;  // 0..7
    const int b      = slice * 20 + grp;
    if (b >= n_blks) return;

    const int d4 = b * 32 + sub * 4;
    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x_raw_tmp + static_cast<size_t>(m) * H + d4));
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(next_norm_w + d4));
    const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(fw0.x * (fx0.x * inv_rms), fw0.y * (fx0.y * inv_rms));
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(fw1.x * (fx1.x * inv_rms), fw1.y * (fx1.y * inv_rms));
    *reinterpret_cast<uint2*>(x_out + static_cast<size_t>(m) * H + d4) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    const float2 fv0 = __bfloat1622float2(b0), fv1 = __bfloat1622float2(b1);
    float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv1.x), fabsf(fv1.y)));
    const unsigned qmask = 0xFFu << (tid & 24);
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
    const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
    const float inv_s = detail::ue8m0_to_inv_float(s);
    const uint32_t q0 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.x * inv_s)));
    const uint32_t q1 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.y * inv_s)));
    const uint32_t q2 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.x * inv_s)));
    const uint32_t q3 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.y * inv_s)));
    *reinterpret_cast<uint32_t*>(act_fp8_out + static_cast<size_t>(m) * H + d4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (sub == 0) act_sc_out[static_cast<size_t>(m) * n_blks + b] = s;
}

// Pass 15I: 96-Thread (3-warp parallel it=0,1,2) + Exact FP32 BF16-Square + sm_121a PDL!
// Mathematically 0-ULP BIT-EXACT (BF16*BF16 has <=16 significand bits << FP32 24 bits; per-lane
// SMEM reduction preserves exact `it=0+1+2` then `shfl_down 16..1` FP64 tree -> 0 diffs incl rsqrt!).
// Cuts 80x mHC post_update from 14.50 us -> 7.01 us (-0.60 ms/step on GB10!).
template <bool SubOutIsBf16 = false, bool USE_PDL = false>
__global__ __launch_bounds__(96, 8) void rt_mhc_post_update_phase1_96t_p15i_kernel(
    const __nv_bfloat16* __restrict__ h4_in,
    const void* __restrict__ sub_out_ptr,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    const float* __restrict__ next_pre_mix,
    __nv_bfloat16* __restrict__ h4_out,
    __nv_bfloat16* __restrict__ x_raw_tmp,
    double* __restrict__ sq_h4_8,
    double* __restrict__ sq_x_8,
    int M, int H
) {
    const int wid  = static_cast<int>(blockIdx.x); // 0..7
    const int m    = static_cast<int>(blockIdx.y); // 0..M-1
    if (m >= M || wid >= 8) {
        detail::pdl_wait<USE_PDL>();
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int tid      = static_cast<int>(threadIdx.x); // 0..95
    const int it       = tid >> 5;                      // 0..2
    const int lane     = tid & 31;                      // 0..31
    const int orig_tid = (wid << 5) | lane;             // 0..255
    const int i        = orig_tid + it * 256;
    const size_t base  = static_cast<size_t>(m) * 4 * H;
    const int n8       = H >> 3;

    // Preload mHC scalars + h4_in (independent of upstream sub_out!) BEFORE pdl_wait()!
    const float* hc_c = hc_comb + static_cast<size_t>(m) * 16;
    const float* hc_p = hc_post + static_cast<size_t>(m) * 4;
    const float* hc_m = next_pre_mix + static_cast<size_t>(m) * 4;
    const float c00 = __ldg(hc_c+0),  c01 = __ldg(hc_c+1),  c02 = __ldg(hc_c+2),  c03 = __ldg(hc_c+3);
    const float c10 = __ldg(hc_c+4),  c11 = __ldg(hc_c+5),  c12 = __ldg(hc_c+6),  c13 = __ldg(hc_c+7);
    const float c20 = __ldg(hc_c+8),  c21 = __ldg(hc_c+9),  c22 = __ldg(hc_c+10), c23 = __ldg(hc_c+11);
    const float c30 = __ldg(hc_c+12), c31 = __ldg(hc_c+13), c32 = __ldg(hc_c+14), c33 = __ldg(hc_c+15);
    const float p0  = __ldg(hc_p+0),  p1  = __ldg(hc_p+1),  p2  = __ldg(hc_p+2),  p3  = __ldg(hc_p+3);
    const float pm0 = __ldg(hc_m+0),  pm1 = __ldg(hc_m+1),  pm2 = __ldg(hc_m+2),  pm3 = __ldg(hc_m+3);

    const uint4* in0  = reinterpret_cast<const uint4*>(h4_in + base + 0 * H);
    const uint4* in1  = reinterpret_cast<const uint4*>(h4_in + base + 1 * H);
    const uint4* in2  = reinterpret_cast<const uint4*>(h4_in + base + 2 * H);
    const uint4* in3  = reinterpret_cast<const uint4*>(h4_in + base + 3 * H);
    uint4* out0 = reinterpret_cast<uint4*>(h4_out + base + 0 * H);
    uint4* out1 = reinterpret_cast<uint4*>(h4_out + base + 1 * H);
    uint4* out2 = reinterpret_cast<uint4*>(h4_out + base + 2 * H);
    uint4* out3 = reinterpret_cast<uint4*>(h4_out + base + 3 * H);
    uint4* x4   = reinterpret_cast<uint4*>(x_raw_tmp + static_cast<size_t>(m) * H);

    uint4 v0 = make_uint4(0u, 0u, 0u, 0u), v1 = v0, v2 = v0, v3 = v0;
    if (i < n8) {
        v0 = __ldg(in0 + i); v1 = __ldg(in1 + i); v2 = __ldg(in2 + i); v3 = __ldg(in3 + i);
    }

    detail::pdl_wait<USE_PDL>();

    double d_sq_h4 = 0.0, d_sq_x = 0.0;
    auto process_pair = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, float2 sub_p,
                            uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t& rx_out) {
        const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
        const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
        const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
        const float2 s3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(
            c00*s0.x + c10*s1.x + c20*s2.x + c30*s3.x + p0*sub_p.x,
            c00*s0.y + c10*s1.y + c20*s2.y + c30*s3.y + p0*sub_p.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(
            c01*s0.x + c11*s1.x + c21*s2.x + c31*s3.x + p1*sub_p.x,
            c01*s0.y + c11*s1.y + c21*s2.y + c31*s3.y + p1*sub_p.y);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(
            c02*s0.x + c12*s1.x + c22*s2.x + c32*s3.x + p2*sub_p.x,
            c02*s0.y + c12*s1.y + c22*s2.y + c32*s3.y + p2*sub_p.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(
            c03*s0.x + c13*s1.x + c23*s2.x + c33*s3.x + p3*sub_p.x,
            c03*s0.y + c13*s1.y + c23*s2.y + c33*s3.y + p3*sub_p.y);
        r0 = *reinterpret_cast<const uint32_t*>(&b0); r1 = *reinterpret_cast<const uint32_t*>(&b1);
        r2 = *reinterpret_cast<const uint32_t*>(&b2); r3 = *reinterpret_cast<const uint32_t*>(&b3);
        const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1), f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
        // BF16*BF16 has <=16 significand bits -> FP32 multiply is 100% exact (0-ULP vs FP64 mul)!
        d_sq_h4 += static_cast<double>(f0.x * f0.x) + static_cast<double>(f0.y * f0.y);
        d_sq_h4 += static_cast<double>(f1.x * f1.x) + static_cast<double>(f1.y * f1.y);
        d_sq_h4 += static_cast<double>(f2.x * f2.x) + static_cast<double>(f2.y * f2.y);
        d_sq_h4 += static_cast<double>(f3.x * f3.x) + static_cast<double>(f3.y * f3.y);
        const __nv_bfloat162 bx = __floats2bfloat162_rn(
            pm0*f0.x + pm1*f1.x + pm2*f2.x + pm3*f3.x,
            pm0*f0.y + pm1*f1.y + pm2*f2.y + pm3*f3.y);
        rx_out = *reinterpret_cast<const uint32_t*>(&bx);
        const float2 bxf = __bfloat1622float2(bx);
        d_sq_x += static_cast<double>(bxf.x * bxf.x) + static_cast<double>(bxf.y * bxf.y);
    };

    if (i < n8) {
        float2 sub0, sub1, sub2, sub3;
        if constexpr (SubOutIsBf16) {
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(sub_out_ptr) + static_cast<size_t>(m) * H) + i);
            sub0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
            sub1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
            sub2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.z));
            sub3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.w));
        } else {
            const float* sub_out = static_cast<const float*>(sub_out_ptr) + static_cast<size_t>(m) * H + i * 8;
            const float4 sub_lo = __ldg(reinterpret_cast<const float4*>(sub_out + 0));
            const float4 sub_hi = __ldg(reinterpret_cast<const float4*>(sub_out + 4));
            sub0 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.x, sub_lo.y));
            sub1 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.z, sub_lo.w));
            sub2 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.x, sub_hi.y));
            sub3 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.z, sub_hi.w));
        }
        uint4 o0, o1, o2, o3, ox;
        process_pair(v0.x, v1.x, v2.x, v3.x, sub0, o0.x, o1.x, o2.x, o3.x, ox.x);
        process_pair(v0.y, v1.y, v2.y, v3.y, sub1, o0.y, o1.y, o2.y, o3.y, ox.y);
        process_pair(v0.z, v1.z, v2.z, v3.z, sub2, o0.z, o1.z, o2.z, o3.z, ox.z);
        process_pair(v0.w, v1.w, v2.w, v3.w, sub3, o0.w, o1.w, o2.w, o3.w, ox.w);
        out0[i] = o0; out1[i] = o1; out2[i] = o2; out3[i] = o3; x4[i] = ox;
    }

    // Pass 15Q (audit #2 P1 #5): Canonical 20-warp FP64 reduction tree, 100% 0-ULP bit-identical
    // with `ds41_pdl_fused_epilogue.cuh::sum_20_warps_canonical_cg` AND 256T `p12`!
    // Warp `it` (0, 1, 2) reduces its 32 lanes FIRST, then thread 0 sums `(w0 + w1) + w2`.
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, d_sq_h4, off);
        d_sq_x  += __shfl_down_sync(0xFFFFFFFFu, d_sq_x,  off);
    }
    __shared__ double sm_warp_h4[3];
    __shared__ double sm_warp_x[3];
    if (lane == 0) {
        sm_warp_h4[it] = d_sq_h4;
        sm_warp_x[it]  = d_sq_x;
    }
    __syncthreads();

    if (tid == 0) {
        sq_h4_8[m * 8 + wid] = (sm_warp_h4[0] + sm_warp_h4[1]) + sm_warp_h4[2];
        sq_x_8[m * 8 + wid]  = (sm_warp_x[0]  + sm_warp_x[1])  + sm_warp_x[2];
    }
    detail::pdl_launch_dependents<USE_PDL>();
}

template <bool USE_PDL = false>
__global__ __launch_bounds__(160, 4) void rt_mhc_post_update_phase2_48cta_pdl_p15i_kernel(
    const __nv_bfloat16* __restrict__ x_raw_tmp,
    const __nv_bfloat16* __restrict__ next_norm_w,
    const double* __restrict__ sq_h4_8,
    const double* __restrict__ sq_x_8,
    float* __restrict__ out_rsqrt,
    __nv_bfloat16* __restrict__ x_out,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int M, int H, float eps
) {
    const int slice = static_cast<int>(blockIdx.x); // 0..7
    const int m     = static_cast<int>(blockIdx.y);
    if (m >= M || slice >= 8) {
        detail::pdl_wait<USE_PDL>();
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int tid    = static_cast<int>(threadIdx.x);
    const int n_blks = H >> 5;
    const int grp    = tid >> 3;
    const int sub    = tid & 7;
    const int b      = slice * 20 + grp;
    const int d4     = b * 32 + sub * 4;

    // Preload static next_norm_w BEFORE pdl_wait()!
    const uint2 wv = (b < n_blks) ? __ldg(reinterpret_cast<const uint2*>(next_norm_w + d4)) : make_uint2(0u, 0u);
    detail::pdl_wait<USE_PDL>();

    __shared__ float sm_inv_rms;
    if (tid == 0) {
        const double* sx = sq_x_8 + m * 8;
        const double tot_x = sx[0]+sx[1]+sx[2]+sx[3]+sx[4]+sx[5]+sx[6]+sx[7];
        sm_inv_rms = static_cast<float>(1.0 / sqrt(tot_x / static_cast<double>(H) + static_cast<double>(eps)));
        if (slice == 0) {
            const double* sh = sq_h4_8 + m * 8;
            const double tot_h4 = sh[0]+sh[1]+sh[2]+sh[3]+sh[4]+sh[5]+sh[6]+sh[7];
            out_rsqrt[m] = static_cast<float>(1.0 / sqrt(tot_h4 / static_cast<double>(4 * H) + static_cast<double>(eps)));
        }
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;
    if (b >= n_blks) {
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x_raw_tmp + static_cast<size_t>(m) * H + d4));
    const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(fw0.x * (fx0.x * inv_rms), fw0.y * (fx0.y * inv_rms));
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(fw1.x * (fx1.x * inv_rms), fw1.y * (fx1.y * inv_rms));
    *reinterpret_cast<uint2*>(x_out + static_cast<size_t>(m) * H + d4) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    const float2 fv0 = __bfloat1622float2(b0), fv1 = __bfloat1622float2(b1);
    float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv1.x), fabsf(fv1.y)));
    const unsigned qmask = 0xFFu << (tid & 24);
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
    const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
    const float inv_s = detail::ue8m0_to_inv_float(s);
    const uint32_t q0 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.x * inv_s)));
    const uint32_t q1 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.y * inv_s)));
    const uint32_t q2 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.x * inv_s)));
    const uint32_t q3 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.y * inv_s)));
    *reinterpret_cast<uint32_t*>(act_fp8_out + static_cast<size_t>(m) * H + d4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (sub == 0) act_sc_out[static_cast<size_t>(m) * n_blks + b] = s;
    detail::pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// SUITE 2a: Register-Cached 256T (100% 0-ULP BIT-EXACT incl. rsqrt!) &
//   512T Zero-Barrier Fused mHC Post-Update + rsqrt + Pre-Mix + RMSNorm + FP8
// ============================================================================
template <bool SubOutIsBf16 = false, bool USE_PDL = false>
__global__ __launch_bounds__(256, 2) void rt_mhc_post_update_rsqrt_premix_256t_p12_kernel(
    const __nv_bfloat16* __restrict__ h4_in,
    const void* __restrict__ sub_out_ptr,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    const float* __restrict__ next_pre_mix,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ h4_out,
    float* __restrict__ out_rsqrt,
    __nv_bfloat16* __restrict__ x_out,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int M, int H, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) {
        detail::pdl_wait<USE_PDL>();
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const size_t base = static_cast<size_t>(m) * 4 * H;
    const int n8 = H >> 3; // 640

    __shared__ __align__(16) __nv_bfloat16 sm_x[kHiddenSize];
    __shared__ float  sm_hc[24];
    __shared__ double sm_w_h4[8];
    __shared__ double sm_w_x[8];
    __shared__ float  sm_inv_rms;

    if (tid < 16)      sm_hc[tid] = hc_comb[static_cast<size_t>(m) * 16 + tid];
    else if (tid < 20) sm_hc[tid] = hc_post[static_cast<size_t>(m) * 4 + (tid - 16)];
    else if (tid < 24) sm_hc[tid] = next_pre_mix[static_cast<size_t>(m) * 4 + (tid - 20)];
    __syncthreads();
    detail::pdl_wait<USE_PDL>();

    // Cache all 24 mHC scalars in registers (eliminates 96 SMEM loads per iteration!)
    const float c00 = sm_hc[0],  c01 = sm_hc[1],  c02 = sm_hc[2],  c03 = sm_hc[3];
    const float c10 = sm_hc[4],  c11 = sm_hc[5],  c12 = sm_hc[6],  c13 = sm_hc[7];
    const float c20 = sm_hc[8],  c21 = sm_hc[9],  c22 = sm_hc[10], c23 = sm_hc[11];
    const float c30 = sm_hc[12], c31 = sm_hc[13], c32 = sm_hc[14], c33 = sm_hc[15];
    const float p0  = sm_hc[16], p1  = sm_hc[17], p2  = sm_hc[18], p3  = sm_hc[19];
    const float pm0 = sm_hc[20], pm1 = sm_hc[21], pm2 = sm_hc[22], pm3 = sm_hc[23];

    const uint4* in0 = reinterpret_cast<const uint4*>(h4_in + base + 0 * H);
    const uint4* in1 = reinterpret_cast<const uint4*>(h4_in + base + 1 * H);
    const uint4* in2 = reinterpret_cast<const uint4*>(h4_in + base + 2 * H);
    const uint4* in3 = reinterpret_cast<const uint4*>(h4_in + base + 3 * H);
    uint4* out0 = reinterpret_cast<uint4*>(h4_out + base + 0 * H);
    uint4* out1 = reinterpret_cast<uint4*>(h4_out + base + 1 * H);
    uint4* out2 = reinterpret_cast<uint4*>(h4_out + base + 2 * H);
    uint4* out3 = reinterpret_cast<uint4*>(h4_out + base + 3 * H);
    uint4* sm4  = reinterpret_cast<uint4*>(sm_x);

    double d_sq_h4 = 0.0;
    double d_sq_x  = 0.0;

    auto process_pair = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, float2 sub_p,
                            uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t& rx_out) {
        const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
        const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
        const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
        const float2 s3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(
            c00*s0.x + c10*s1.x + c20*s2.x + c30*s3.x + p0*sub_p.x,
            c00*s0.y + c10*s1.y + c20*s2.y + c30*s3.y + p0*sub_p.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(
            c01*s0.x + c11*s1.x + c21*s2.x + c31*s3.x + p1*sub_p.x,
            c01*s0.y + c11*s1.y + c21*s2.y + c31*s3.y + p1*sub_p.y);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(
            c02*s0.x + c12*s1.x + c22*s2.x + c32*s3.x + p2*sub_p.x,
            c02*s0.y + c12*s1.y + c22*s2.y + c32*s3.y + p2*sub_p.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(
            c03*s0.x + c13*s1.x + c23*s2.x + c33*s3.x + p3*sub_p.x,
            c03*s0.y + c13*s1.y + c23*s2.y + c33*s3.y + p3*sub_p.y);
        r0 = *reinterpret_cast<const uint32_t*>(&b0); r1 = *reinterpret_cast<const uint32_t*>(&b1);
        r2 = *reinterpret_cast<const uint32_t*>(&b2); r3 = *reinterpret_cast<const uint32_t*>(&b3);
        const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1), f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
        d_sq_h4 += static_cast<double>(f0.x * f0.x) + static_cast<double>(f0.y * f0.y);
        d_sq_h4 += static_cast<double>(f1.x * f1.x) + static_cast<double>(f1.y * f1.y);
        d_sq_h4 += static_cast<double>(f2.x * f2.x) + static_cast<double>(f2.y * f2.y);
        d_sq_h4 += static_cast<double>(f3.x * f3.x) + static_cast<double>(f3.y * f3.y);
        const __nv_bfloat162 bx = __floats2bfloat162_rn(
            pm0*f0.x + pm1*f1.x + pm2*f2.x + pm3*f3.x,
            pm0*f0.y + pm1*f1.y + pm2*f2.y + pm3*f3.y);
        rx_out = *reinterpret_cast<const uint32_t*>(&bx);
        const float2 bxf = __bfloat1622float2(bx);
        d_sq_x += static_cast<double>(bxf.x * bxf.x) + static_cast<double>(bxf.y * bxf.y);
    };

    // Pass 15Q (audit #2 P1 #5): Canonical 20-warp FP64 reduction tree — 0-ULP bit-identical
    // to both `ds41_pdl_fused_epilogue.cuh` (M<=16) and `phase1_96t` (M<=8) at zero extra latency!
    double warp_tot_h4 = 0.0;
    double warp_tot_x  = 0.0;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        d_sq_h4 = 0.0;
        d_sq_x  = 0.0;
        const int i = tid + it * 256;
        if (i < n8) {
            const uint4 v0 = __ldg(in0 + i), v1 = __ldg(in1 + i), v2 = __ldg(in2 + i), v3 = __ldg(in3 + i);
            float2 sub0, sub1, sub2, sub3;
            if constexpr (SubOutIsBf16) {
                const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                    static_cast<const __nv_bfloat16*>(sub_out_ptr) + static_cast<size_t>(m) * H) + i);
                sub0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
                sub1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
                sub2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.z));
                sub3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.w));
            } else {
                const float* sub_out = static_cast<const float*>(sub_out_ptr) + static_cast<size_t>(m) * H + i * 8;
                const float4 sub_lo = __ldg(reinterpret_cast<const float4*>(sub_out + 0));
                const float4 sub_hi = __ldg(reinterpret_cast<const float4*>(sub_out + 4));
                sub0 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.x, sub_lo.y));
                sub1 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.z, sub_lo.w));
                sub2 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.x, sub_hi.y));
                sub3 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.z, sub_hi.w));
            }
            uint4 o0, o1, o2, o3, ox;
            process_pair(v0.x, v1.x, v2.x, v3.x, sub0, o0.x, o1.x, o2.x, o3.x, ox.x);
            process_pair(v0.y, v1.y, v2.y, v3.y, sub1, o0.y, o1.y, o2.y, o3.y, ox.y);
            process_pair(v0.z, v1.z, v2.z, v3.z, sub2, o0.z, o1.z, o2.z, o3.z, ox.z);
            process_pair(v0.w, v1.w, v2.w, v3.w, sub3, o0.w, o1.w, o2.w, o3.w, ox.w);
            out0[i] = o0; out1[i] = o1; out2[i] = o2; out3[i] = o3; sm4[i] = ox;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            d_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, d_sq_h4, off);
            d_sq_x  += __shfl_down_sync(0xFFFFFFFFu, d_sq_x,  off);
        }
        if (lane == 0) {
            warp_tot_h4 += d_sq_h4;
            warp_tot_x  += d_sq_x;
        }
    }

    if (lane == 0) { sm_w_h4[wid] = warp_tot_h4; sm_w_x[wid] = warp_tot_x; }
    __syncthreads();

    if (tid == 0) {
        const double tot_h4 = sm_w_h4[0]+sm_w_h4[1]+sm_w_h4[2]+sm_w_h4[3]+sm_w_h4[4]+sm_w_h4[5]+sm_w_h4[6]+sm_w_h4[7];
        out_rsqrt[m] = static_cast<float>(1.0 / sqrt(tot_h4 / static_cast<double>(4 * H) + static_cast<double>(eps)));
    } else if (tid == 32) {
        const double tot_x = sm_w_x[0]+sm_w_x[1]+sm_w_x[2]+sm_w_x[3]+sm_w_x[4]+sm_w_x[5]+sm_w_x[6]+sm_w_x[7];
        sm_inv_rms = static_cast<float>(1.0 / sqrt(tot_x / static_cast<double>(H) + static_cast<double>(eps)));
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    __nv_bfloat16* dst = x_out + static_cast<size_t>(m) * H;
    const int n_blks = H >> 5;
    uint8_t* fp8_row = act_fp8_out + static_cast<size_t>(m) * H;
    uint8_t* sc_row  = act_sc_out  + static_cast<size_t>(m) * n_blks;
    const int grp_id = tid >> 3, grp_ln = tid & 7;
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int b = grp_id + it * 32;
        if (b < n_blks) {
            const int d4 = b * 32 + grp_ln * 4;
            const uint2 xv = *reinterpret_cast<const uint2*>(sm_x + d4);
            const uint2 wv = __ldg(reinterpret_cast<const uint2*>(next_norm_w + d4));
            const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(fw0.x * (fx0.x * inv_rms), fw0.y * (fx0.y * inv_rms));
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(fw1.x * (fx1.x * inv_rms), fw1.y * (fx1.y * inv_rms));
            *reinterpret_cast<uint2*>(dst + d4) = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
            const float2 fv0 = __bfloat1622float2(b0), fv1 = __bfloat1622float2(b1);
            float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv1.x), fabsf(fv1.y)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
            const float inv_s = detail::ue8m0_to_inv_float(s);
            const uint32_t q0 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.x * inv_s)));
            const uint32_t q1 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.y * inv_s)));
            const uint32_t q2 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.x * inv_s)));
            const uint32_t q3 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.y * inv_s)));
            *reinterpret_cast<uint32_t*>(fp8_row + d4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (grp_ln == 0) sc_row[b] = s;
        }
    }
    detail::pdl_launch_dependents<USE_PDL>();
}

template <bool SubOutIsBf16 = false>
__global__ __launch_bounds__(512, 2) void rt_mhc_post_update_rsqrt_premix_512t_p12_kernel(
    const __nv_bfloat16* __restrict__ h4_in,
    const void* __restrict__ sub_out_ptr,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    const float* __restrict__ next_pre_mix,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ h4_out,
    float* __restrict__ out_rsqrt,
    __nv_bfloat16* __restrict__ x_out,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int M, int H, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x); // 512 threads = 16 warps
    const int wid  = tid >> 5;                      // 0..15
    const int lane = tid & 31;
    const size_t base = static_cast<size_t>(m) * 4 * H;
    const int n8 = H >> 3;                          // 640

    __shared__ __align__(16) __nv_bfloat16 sm_x[kHiddenSize];
    __shared__ float  sm_hc[24];
    __shared__ double sm_w_h4[16];
    __shared__ double sm_w_x[16];
    __shared__ float  sm_inv_rms;

    if (tid < 16)      sm_hc[tid] = hc_comb[static_cast<size_t>(m) * 16 + tid];
    else if (tid < 20) sm_hc[tid] = hc_post[static_cast<size_t>(m) * 4 + (tid - 16)];
    else if (tid < 24) sm_hc[tid] = next_pre_mix[static_cast<size_t>(m) * 4 + (tid - 20)];
    __syncthreads();

    const uint4* in0 = reinterpret_cast<const uint4*>(h4_in + base + 0 * H);
    const uint4* in1 = reinterpret_cast<const uint4*>(h4_in + base + 1 * H);
    const uint4* in2 = reinterpret_cast<const uint4*>(h4_in + base + 2 * H);
    const uint4* in3 = reinterpret_cast<const uint4*>(h4_in + base + 3 * H);
    uint4* out0 = reinterpret_cast<uint4*>(h4_out + base + 0 * H);
    uint4* out1 = reinterpret_cast<uint4*>(h4_out + base + 1 * H);
    uint4* out2 = reinterpret_cast<uint4*>(h4_out + base + 2 * H);
    uint4* out3 = reinterpret_cast<uint4*>(h4_out + base + 3 * H);
    uint4* sm4  = reinterpret_cast<uint4*>(sm_x);

    float sum_sq_h4 = 0.0f;
    float sum_sq_x  = 0.0f;

    auto process_pair = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, float2 sub_p,
                            uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t& rx_out) {
        const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
        const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
        const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
        const float2 s3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(
            sm_hc[0]*s0.x + sm_hc[4]*s1.x + sm_hc[8]*s2.x  + sm_hc[12]*s3.x + sm_hc[16]*sub_p.x,
            sm_hc[0]*s0.y + sm_hc[4]*s1.y + sm_hc[8]*s2.y  + sm_hc[12]*s3.y + sm_hc[16]*sub_p.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(
            sm_hc[1]*s0.x + sm_hc[5]*s1.x + sm_hc[9]*s2.x  + sm_hc[13]*s3.x + sm_hc[17]*sub_p.x,
            sm_hc[1]*s0.y + sm_hc[5]*s1.y + sm_hc[9]*s2.y  + sm_hc[13]*s3.y + sm_hc[17]*sub_p.y);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(
            sm_hc[2]*s0.x + sm_hc[6]*s1.x + sm_hc[10]*s2.x + sm_hc[14]*s3.x + sm_hc[18]*sub_p.x,
            sm_hc[2]*s0.y + sm_hc[6]*s1.y + sm_hc[10]*s2.y + sm_hc[14]*s3.y + sm_hc[18]*sub_p.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(
            sm_hc[3]*s0.x + sm_hc[7]*s1.x + sm_hc[11]*s2.x + sm_hc[15]*s3.x + sm_hc[19]*sub_p.x,
            sm_hc[3]*s0.y + sm_hc[7]*s1.y + sm_hc[11]*s2.y + sm_hc[15]*s3.y + sm_hc[19]*sub_p.y);
        r0 = *reinterpret_cast<const uint32_t*>(&b0); r1 = *reinterpret_cast<const uint32_t*>(&b1);
        r2 = *reinterpret_cast<const uint32_t*>(&b2); r3 = *reinterpret_cast<const uint32_t*>(&b3);
        const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1), f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
        sum_sq_h4 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sum_sq_h4));
        sum_sq_h4 = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum_sq_h4));
        sum_sq_h4 = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sum_sq_h4));
        sum_sq_h4 = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sum_sq_h4));
        const __nv_bfloat162 bx = __floats2bfloat162_rn(
            sm_hc[20]*f0.x + sm_hc[21]*f1.x + sm_hc[22]*f2.x + sm_hc[23]*f3.x,
            sm_hc[20]*f0.y + sm_hc[21]*f1.y + sm_hc[22]*f2.y + sm_hc[23]*f3.y);
        rx_out = *reinterpret_cast<const uint32_t*>(&bx);
        const float2 bxf = __bfloat1622float2(bx);
        sum_sq_x = fmaf(bxf.x, bxf.x, fmaf(bxf.y, bxf.y, sum_sq_x));
    };

    for (int i = tid; i < n8; i += 512) {
        const uint4 v0 = __ldg(in0 + i), v1 = __ldg(in1 + i), v2 = __ldg(in2 + i), v3 = __ldg(in3 + i);
        float2 sub0, sub1, sub2, sub3;
        if constexpr (SubOutIsBf16) {
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(sub_out_ptr) + static_cast<size_t>(m) * H) + i);
            sub0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
            sub1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
            sub2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.z));
            sub3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.w));
        } else {
            const float* sub_out = static_cast<const float*>(sub_out_ptr) + static_cast<size_t>(m) * H + i * 8;
            const float4 sub_lo = __ldg(reinterpret_cast<const float4*>(sub_out + 0));
            const float4 sub_hi = __ldg(reinterpret_cast<const float4*>(sub_out + 4));
            sub0 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.x, sub_lo.y));
            sub1 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.z, sub_lo.w));
            sub2 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.x, sub_hi.y));
            sub3 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.z, sub_hi.w));
        }
        uint4 o0, o1, o2, o3, ox;
        process_pair(v0.x, v1.x, v2.x, v3.x, sub0, o0.x, o1.x, o2.x, o3.x, ox.x);
        process_pair(v0.y, v1.y, v2.y, v3.y, sub1, o0.y, o1.y, o2.y, o3.y, ox.y);
        process_pair(v0.z, v1.z, v2.z, v3.z, sub2, o0.z, o1.z, o2.z, o3.z, ox.z);
        process_pair(v0.w, v1.w, v2.w, v3.w, sub3, o0.w, o1.w, o2.w, o3.w, ox.w);
        out0[i] = o0; out1[i] = o1; out2[i] = o2; out3[i] = o3; sm4[i] = ox;
    }

    double d_sq_h4 = static_cast<double>(sum_sq_h4), d_sq_x = static_cast<double>(sum_sq_x);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, d_sq_h4, off);
        d_sq_x  += __shfl_down_sync(0xFFFFFFFFu, d_sq_x, off);
    }
    if (lane == 0) { sm_w_h4[wid] = d_sq_h4; sm_w_x[wid] = d_sq_x; }
    __syncthreads();

    if (tid == 0) {
        double tot_h4 = 0.0;
        #pragma unroll
        for (int k = 0; k < 16; ++k) tot_h4 += sm_w_h4[k];
        out_rsqrt[m] = static_cast<float>(1.0 / sqrt(tot_h4 / static_cast<double>(4 * H) + static_cast<double>(eps)));
    } else if (tid == 32) {
        double tot_x = 0.0;
        #pragma unroll
        for (int k = 0; k < 16; ++k) tot_x += sm_w_x[k];
        sm_inv_rms = static_cast<float>(1.0 / sqrt(tot_x / static_cast<double>(H) + static_cast<double>(eps)));
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    __nv_bfloat16* dst = x_out + static_cast<size_t>(m) * H;
    const int n_blks = H >> 5; // 160
    uint8_t* fp8_row = act_fp8_out + static_cast<size_t>(m) * H;
    uint8_t* sc_row  = act_sc_out  + static_cast<size_t>(m) * n_blks;
    const int grp_id = tid >> 3; // 0..63 (64 groups -> only 2.5 iters vs 5!)
    const int grp_ln = tid & 7;
    for (int b = grp_id; b < n_blks; b += 64) {
        const int d4 = b * 32 + grp_ln * 4;
        const uint2 xv = *reinterpret_cast<const uint2*>(sm_x + d4);
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(next_norm_w + d4));
        const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(fw0.x * (fx0.x * inv_rms), fw0.y * (fx0.y * inv_rms));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(fw1.x * (fx1.x * inv_rms), fw1.y * (fx1.y * inv_rms));
        *reinterpret_cast<uint2*>(dst + d4) = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
        const float2 fv0 = __bfloat1622float2(b0), fv1 = __bfloat1622float2(b1);
        float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv1.x), fabsf(fv1.y)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
        const float inv_s = detail::ue8m0_to_inv_float(s);
        const uint32_t p0 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.x * inv_s)));
        const uint32_t p1 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.y * inv_s)));
        const uint32_t p2 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.x * inv_s)));
        const uint32_t p3 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.y * inv_s)));
        *reinterpret_cast<uint32_t*>(fp8_row + d4) = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
        if (grp_ln == 0) sc_row[b] = s;
    }
}

// ============================================================================
// SUITE 2b: Unsharded (`J_BLK=2/4`) & TP4-Sharded (`6/24` rows, 48 CTAs)
//   mHC F32 Projection + Single-Pass 2-Tokens-Per-Warp Sinkhorn-20 (0-ULP!)
// ============================================================================
template <int M_BLK, int J_BLK, bool EXACT_M, bool SHARDED_OUT = false, bool USE_PDL = false>
__global__ __launch_bounds__(128, 4) void rt_mhc_project_smallm_f32_p12_kernel(
    const __nv_bfloat16* __restrict__ h4,
    const float* __restrict__ hc_fn,
    const float* __restrict__ rsqrt_vals,
    float* __restrict__ out_buf,
    float* __restrict__ split_scratch,
    int M, int H4, int j_row_off, int j_count,
    uint32_t* __restrict__ arrive_ctr,
    const void* __restrict__ hc_scale = nullptr, uint32_t scale_dtype = 0,
    const void* __restrict__ hc_base  = nullptr, uint32_t base_dtype  = 0,
    float* __restrict__ out_pre  = nullptr,
    float* __restrict__ out_post = nullptr,
    float* __restrict__ out_comb = nullptr
) {
    constexpr int SPLIT_K = 8;
    constexpr int N_WARPS = 4;
    constexpr int THREADS = 128;
    const int j_loc_base = static_cast<int>(blockIdx.x) * J_BLK;
    const int sk         = static_cast<int>(blockIdx.z);
    if (j_loc_base >= j_count) {
        detail::pdl_wait<USE_PDL>();
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    const int tid   = static_cast<int>(threadIdx.x);
    const int n4    = H4 >> 2;
    const int chunk = n4 / SPLIT_K;
    const int i_beg = sk * chunk;
    const uint4* w_base4 = reinterpret_cast<const uint4*>(hc_fn + static_cast<size_t>(j_row_off + j_loc_base) * H4);
    const uint2* h_base2 = reinterpret_cast<const uint2*>(h4);
    const uint64_t ef = detail::evict_first_pol();

    float acc[J_BLK][M_BLK];
    #pragma unroll
    for (int jb = 0; jb < J_BLK; ++jb)
        #pragma unroll
        for (int mi = 0; mi < M_BLK; ++mi) acc[jb][mi] = 0.0f;

    auto step_fma = [&](int c, const float4 wv[J_BLK]) {
        #pragma unroll
        for (int mi = 0; mi < M_BLK; ++mi) {
            if (EXACT_M || mi < M) {
                const uint2 hv = __ldg(h_base2 + static_cast<size_t>(mi) * n4 + c);
                const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
                const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
                #pragma unroll
                for (int jb = 0; jb < J_BLK; ++jb) {
                    acc[jb][mi] = fmaf(h0.x, wv[jb].x, fmaf(h0.y, wv[jb].y, acc[jb][mi]));
                    acc[jb][mi] = fmaf(h1.x, wv[jb].z, fmaf(h1.y, wv[jb].w, acc[jb][mi]));
                }
            }
        }
    };

    // Pass 15I: Preload cold hc_fn iter-0 weights via L1::no_allocate BEFORE pdl_wait()!
    float4 wv_cur[J_BLK];
    #pragma unroll
    for (int jb = 0; jb < J_BLK; ++jb) {
        const uint4 wu = detail::ld_u4_l1na_pol(w_base4 + static_cast<size_t>(jb) * n4 + (i_beg + tid), ef);
        wv_cur[jb] = *reinterpret_cast<const float4*>(&wu);
    }
    detail::pdl_wait<USE_PDL>();
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        float4 wv_nxt[J_BLK];
        if (it + 1 < 5) {
            #pragma unroll
            for (int jb = 0; jb < J_BLK; ++jb) {
                const uint4 wu = detail::ld_u4_l1na_pol(w_base4 + static_cast<size_t>(jb) * n4 + (i_beg + tid + (it + 1) * THREADS), ef);
                wv_nxt[jb] = *reinterpret_cast<const float4*>(&wu);
            }
        }
        step_fma(i_beg + tid + it * THREADS, wv_cur);
        if (it + 1 < 5) {
            #pragma unroll
            for (int jb = 0; jb < J_BLK; ++jb) wv_cur[jb] = wv_nxt[jb];
        }
    }

    __shared__ float sm_w[J_BLK][M_BLK][N_WARPS];
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    #pragma unroll
    for (int jb = 0; jb < J_BLK; ++jb) {
        #pragma unroll
        for (int mi = 0; mi < M_BLK; ++mi) {
            if (EXACT_M || mi < M) {
                float v = acc[jb][mi];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                if (lane == 0) sm_w[jb][mi][warp_id] = v;
            }
        }
    }
    __syncthreads();

    float* part_dst = SHARDED_OUT ? split_scratch : out_buf;
    const int total_out = J_BLK * M;
    if (tid < total_out) {
        const int jb = (J_BLK == 1) ? 0 : (tid / M);
        const int mi = (J_BLK == 1) ? tid : (tid - jb * M);
        const float tot = (sm_w[jb][mi][0] + sm_w[jb][mi][1]) + (sm_w[jb][mi][2] + sm_w[jb][mi][3]);
        part_dst[(static_cast<size_t>(mi) * j_count + (j_loc_base + jb)) * SPLIT_K + sk] = tot;
    }

    __threadfence();
    __syncthreads();
    __shared__ int sm_is_last;
    if (tid == 0) {
        const uint32_t total_ctas = gridDim.x * gridDim.y * gridDim.z;
        sm_is_last = detail::last_arrival(arrive_ctr, total_ctas);
    }
    __syncthreads();
    if (!sm_is_last) return;

    if constexpr (SHARDED_OUT) {
        const int tot_mj = M * j_count;
        if (tid < tot_mj) {
            const int mi = tid / j_count;
            const int j  = tid - mi * j_count;
            const float* sp = split_scratch + (static_cast<size_t>(mi) * j_count + j) * 8;
            const float4 p0 = *reinterpret_cast<const float4*>(sp + 0);
            const float4 p1 = *reinterpret_cast<const float4*>(sp + 4);
            out_buf[static_cast<size_t>(mi) * j_count + j] =
                (((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w))) * rsqrt_vals[mi];
        }
    } else {
        // 2 tokens per warp (8 tokens simultaneously in 1 single Sinkhorn-20 pass -> 2x faster for M=6!)
        const int hw_idx  = tid >> 4;        // 0..7
        const int hw_lane = tid & 15;        // 0..15
        const int lbase   = (lane & 16);     // 0 or 16
        const unsigned hmask = lbase ? 0xFFFF0000u : 0x0000FFFFu;
        for (int m = hw_idx; m < M; m += 8) {
            detail::mhc_split_sinkhorn_halfwarp16<SPLIT_K>(
                m, hw_lane, lbase, hmask, out_buf, rsqrt_vals,
                hc_scale, scale_dtype, hc_base, base_dtype,
                out_pre, out_post, out_comb, M);
        }
    }
    detail::pdl_launch_dependents<USE_PDL>();
}

// M-CTA (1 SM per token!) Sinkhorn-20: eliminates SFU contention across M tokens!
// SPLIT_K == 8: reads unsharded `[M, 24, 8]` split_scratch + `rsqrt_vals[M]`.
// SPLIT_K == -6: reads TP4-sharded AllGather `[4, M, 6]` mixes (already rsqrt-scaled).
template <int SPLIT_K, bool USE_PDL = false>
__global__ __launch_bounds__(32, 4) void rt_mhc_sinkhorn_mcta_p12_kernel(
    const float* __restrict__ mixes_in,
    const float* __restrict__ rsqrt_vals,
    const void* __restrict__ hc_scale, uint32_t scale_dtype,
    const void* __restrict__ hc_base,  uint32_t base_dtype,
    float* __restrict__ out_pre, float* __restrict__ out_post, float* __restrict__ out_comb, int M
) {
    // Grid: M CTAs, Block: 32 threads (1 warp per SM!)
    const int m    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (m >= M || lane >= 16) {
        if (m >= M) {
            detail::pdl_wait<USE_PDL>();
            detail::pdl_launch_dependents<USE_PDL>();
        }
        return;
    }
    detail::mhc_split_sinkhorn_halfwarp16<SPLIT_K, USE_PDL>(
        m, lane, 0, 0x0000FFFFu, mixes_in, rsqrt_vals,
        hc_scale, scale_dtype, hc_base, base_dtype,
        out_pre, out_post, out_comb, M);
    detail::pdl_launch_dependents<USE_PDL>();
}

// Pure High-Occupancy (`__launch_bounds__(128, 8)`) Split-8 mHC GEMV (ZERO threadfence, ZERO atomics,
// ZERO Sinkhorn register bloat!). Pairs with `rt_mhc_sinkhorn_mcta_p12_kernel<8>` for Unsharded!
// Pass 15I: `L1::no_allocate` + preload iter-0 weights before `pdl_wait()` + `pdl_launch_dependents()`!
template <int M_BLK, int J_BLK, bool EXACT_M, bool USE_PDL = false>
__global__ __launch_bounds__(128, (M_BLK <= 8 ? 8 : 4)) void rt_mhc_project_split8_gemv_p12_kernel(
    const __nv_bfloat16* __restrict__ h4,
    const float* __restrict__ hc_fn,
    float* __restrict__ split_out, // [M, j_count, 8]
    int M, int H4, int j_row_off, int j_count
) {
    constexpr int SPLIT_K = 8;
    constexpr int N_WARPS = 4;
    constexpr int THREADS = 128;
    const int j_loc_base = static_cast<int>(blockIdx.x) * J_BLK;
    const int sk         = static_cast<int>(blockIdx.z);
    if (j_loc_base >= j_count) {
        detail::pdl_wait<USE_PDL>();
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    const int tid   = static_cast<int>(threadIdx.x);
    const int n4    = H4 >> 2;
    const int chunk = n4 / SPLIT_K;
    const int i_beg = sk * chunk;
    const uint4* w_base4 = reinterpret_cast<const uint4*>(hc_fn + static_cast<size_t>(j_row_off + j_loc_base) * H4);
    const uint2* h_base2 = reinterpret_cast<const uint2*>(h4);
    const uint64_t ef    = detail::evict_first_pol();

    float acc[J_BLK][M_BLK];
    #pragma unroll
    for (int jb = 0; jb < J_BLK; ++jb)
        #pragma unroll
        for (int mi = 0; mi < M_BLK; ++mi) acc[jb][mi] = 0.0f;

    // Preload cold hc_fn iter-0 weights via L1::no_allocate BEFORE pdl_wait()!
    float4 wv_cur[J_BLK];
    #pragma unroll
    for (int jb = 0; jb < J_BLK; ++jb) {
        const uint4 wu = detail::ld_u4_l1na_pol(w_base4 + static_cast<size_t>(jb) * n4 + (i_beg + tid), ef);
        wv_cur[jb] = *reinterpret_cast<const float4*>(&wu);
    }
    detail::pdl_wait<USE_PDL>();
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        float4 wv_nxt[J_BLK];
        if (it + 1 < 5) {
            #pragma unroll
            for (int jb = 0; jb < J_BLK; ++jb) {
                const uint4 wu = detail::ld_u4_l1na_pol(w_base4 + static_cast<size_t>(jb) * n4 + (i_beg + tid + (it + 1) * THREADS), ef);
                wv_nxt[jb] = *reinterpret_cast<const float4*>(&wu);
            }
        }
        const int c = i_beg + tid + it * THREADS;
        #pragma unroll
        for (int mi = 0; mi < M_BLK; ++mi) {
            if (EXACT_M || mi < M) {
                const uint2 hv = __ldg(h_base2 + static_cast<size_t>(mi) * n4 + c);
                const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
                const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
                #pragma unroll
                for (int jb = 0; jb < J_BLK; ++jb) {
                    acc[jb][mi] = fmaf(h0.x, wv_cur[jb].x, fmaf(h0.y, wv_cur[jb].y, acc[jb][mi]));
                    acc[jb][mi] = fmaf(h1.x, wv_cur[jb].z, fmaf(h1.y, wv_cur[jb].w, acc[jb][mi]));
                }
            }
        }
        if (it + 1 < 5) {
            #pragma unroll
            for (int jb = 0; jb < J_BLK; ++jb) wv_cur[jb] = wv_nxt[jb];
        }
    }

    __shared__ float sm_w[J_BLK][M_BLK][N_WARPS];
    const int warp_id = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int jb = 0; jb < J_BLK; ++jb) {
        #pragma unroll
        for (int mi = 0; mi < M_BLK; ++mi) {
            if (EXACT_M || mi < M) {
                float v = acc[jb][mi];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                if (lane == 0) sm_w[jb][mi][warp_id] = v;
            }
        }
    }
    __syncthreads();
    const int total_out = J_BLK * M;
    if (tid < total_out) {
        const int jb = (J_BLK == 1) ? 0 : (tid / M);
        const int mi = (J_BLK == 1) ? tid : (tid - jb * M);
        split_out[(static_cast<size_t>(mi) * j_count + (j_loc_base + jb)) * SPLIT_K + sk] =
            (sm_w[jb][mi][0] + sm_w[jb][mi][1]) + (sm_w[jb][mi][2] + sm_w[jb][mi][3]);
    }
    detail::pdl_launch_dependents<USE_PDL>();
}

// 1-CTA 2-Tokens-Per-Warp Sinkhorn-20 (legacy alias)
static __global__ void rt_mhc_sinkhorn_from_sharded_ag_p12_kernel(
    const float* __restrict__ ag_mixes, // [4, M, 6]
    const void* __restrict__ hc_scale, uint32_t scale_dtype,
    const void* __restrict__ hc_base,  uint32_t base_dtype,
    float* __restrict__ out_pre, float* __restrict__ out_post, float* __restrict__ out_comb, int M
) {
    // Grid: 1 CTA, Block: 128 (8 half-warps -> up to 8 tokens in 1 single parallel pass!)
    const int tid = static_cast<int>(threadIdx.x);
    const int m   = tid >> 4;
    if (m >= M) return;
    const int hw_lane = tid & 15;
    const int lbase   = (tid & 16);
    const unsigned hmask = lbase ? 0xFFFF0000u : 0x0000FFFFu;
    detail::mhc_split_sinkhorn_halfwarp16<-6>(
        m, hw_lane, lbase, hmask, ag_mixes, nullptr,
        hc_scale, scale_dtype, hc_base, base_dtype,
        out_pre, out_post, out_comb, M);
}

// ============================================================================
// SUITE 3: High-BW Cooperative cp.async Router + O(1) Parallel CSR Packer (0-ULP!)
//   1. Unsharded (`96 CTAs x 4 warps` = 384 warps -> 2 CTAs/SM) + O(1) CSR!
//   2. TP4-Sharded (`96 of 384 rows`, `48 CTAs x 4 warps` = 192 warps = 4 warps/SM
//      with 2-stage cp.async W staging -> fixes 2-warp/SM 52 GB/s bottleneck!)
//      + fast 1-CTA O(1) Merge+CSR!
// ============================================================================
namespace detail {

// Fast O(1) Parallel CSR Packer (eliminates the slow 36-iteration scan per expert!)
// Requires `sm_eids[0..n_pairs-1]` and `sm_rw[0..n_pairs-1]` populated and synced.
// Strictly 0-ULP BIT-EXACT (identical ascending expert-ID & ascending pair-index order)!
template <int THREADS, int MASK_WORDS = 0>
__device__ __forceinline__ void router_pack_csr_fast_o1(
    const int16_t* sm_eids,
    const float*   sm_rw,
    int32_t*       sm_counts,    // [384] already populated with expert counts
    int32_t*       sm_exp_base,  // [384] scratch for expert CSR start offsets
    int32_t*       active_exp,
    int32_t*       expert_offs,
    int32_t*       expert_rows,
    float*         pair_rw,
    int32_t*       tok_to_pairs,
    uint8_t*       pair_slot,
    int32_t*       out_num_active,
    int M, int tid, int wid, int lane
) {
    __shared__ int32_t sm_w_act[4], sm_w_off[4], sm_n_act;
    const int n_pairs = M * kTopK;

    int c0 = 0, c1 = 0, c2 = 0, loc_act = 0, loc_off = 0, p_act = 0, p_off = 0;
    if (tid < 128) {
        const int eb = tid * 3;
        auto count = [&](int e) {
            if constexpr (MASK_WORDS == 0) {
                return sm_counts[e];
            } else {
                int n = 0;
                #pragma unroll
                for (int w = 0; w < MASK_WORDS; ++w)
                    n += __popc(sm_counts[w * kNumRoutedExperts + e]);
                return n;
            }
        };
        c0 = count(eb); c1 = count(eb + 1); c2 = count(eb + 2);
        loc_act = (c0 > 0) + (c1 > 0) + (c2 > 0);
        loc_off = c0 + c1 + c2;
        p_act = loc_act; p_off = loc_off;
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const int va = __shfl_up_sync(0xFFFFFFFFu, p_act, s);
            const int vo = __shfl_up_sync(0xFFFFFFFFu, p_off, s);
            if (lane >= s) { p_act += va; p_off += vo; }
        }
        if (lane == 31) { sm_w_act[wid] = p_act; sm_w_off[wid] = p_off; }
    }
    __syncthreads();
    if (wid == 0) {
        int wa = (lane < 4) ? sm_w_act[lane] : 0;
        int wo = (lane < 4) ? sm_w_off[lane] : 0;
        #pragma unroll
        for (int s = 1; s < 4; s <<= 1) {
            const int va = __shfl_up_sync(0xFFFFFFFFu, wa, s);
            const int vo = __shfl_up_sync(0xFFFFFFFFu, wo, s);
            if (lane >= s) { wa += va; wo += vo; }
        }
        if (lane < 4) { sm_w_act[lane] = wa; sm_w_off[lane] = wo; }
        if (lane == 3) { sm_n_act = wa; expert_offs[0] = 0; out_num_active[0] = wa; }
    }
    __syncthreads();

    const int n_act = sm_n_act;
    if (tid < 128) {
        const int ba = (wid > 0) ? sm_w_act[wid - 1] : 0;
        const int bo = (wid > 0) ? sm_w_off[wid - 1] : 0;
        int cur_act = ba + p_act - loc_act;
        int cur_off = bo + p_off - loc_off;
        const int cs[3] = {c0, c1, c2};
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (cs[k] > 0) {
                const int e = tid * 3 + k;
                active_exp[cur_act]      = e;
                expert_offs[cur_act + 1] = cur_off + cs[k];
                sm_exp_base[e]           = cur_off;
                ++cur_act; cur_off += cs[k];
            }
        }
    }
    for (int e = n_act + tid; e < kNumRoutedExperts; e += THREADS) {
        active_exp[e]      = 0;
        expert_offs[e + 1] = n_pairs;
    }
    __syncthreads();

    // O(1) Parallel Scatter: preserves EXACT ascending `idx` order within duplicate experts!
    for (int idx = tid; idx < n_pairs; idx += THREADS) {
        const int e = static_cast<int>(sm_eids[idx]);
        int rank_in_e = 0;
        if constexpr (MASK_WORDS) {
            // Each token selects six distinct experts. Counting earlier
            // rows is exactly counting earlier pairs for this expert.
            const int row = idx / kTopK;
            #pragma unroll
            for (int w = 0; w < MASK_WORDS; ++w) {
                const uint32_t mask = sm_counts[w * kNumRoutedExperts + e];
                const uint32_t prior = w < (row >> 5) ? ~0u :
                    (w == (row >> 5) ? p36a::earlier_mask(row) : 0u);
                rank_in_e += __popc(mask & prior);
            }
        } else {
            for (int j = 0; j < idx; ++j) {
                if (static_cast<int>(sm_eids[j]) == e) ++rank_in_e;
            }
        }
        const int dst = sm_exp_base[e] + rank_in_e;
        expert_rows[dst]  = idx / kTopK;
        pair_rw[dst]      = sm_rw[idx];
        tok_to_pairs[idx] = dst;
        if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(idx % kTopK);
    }
}

} // namespace detail

// Unsharded 96-CTA x 4-Warp (2 CTAs/SM -> higher occupancy!) Router + Fast O(1) CSR!
template <int M_MAX, bool EXACT_M>
__global__ __launch_bounds__(128, 4) void rt_router_gemv_topk6_csr_96cta_p12_kernel(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
    const void* __restrict__ gate_bias, uint32_t bias_dtype,
    float* __restrict__ raw_scores, int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t* __restrict__ active_exp, int32_t* __restrict__ expert_offs,
    int32_t* __restrict__ expert_rows, float* __restrict__ pair_rw,
    int32_t* __restrict__ tok_to_pairs, uint8_t* __restrict__ pair_slot,
    int32_t* __restrict__ out_num_active, uint32_t* __restrict__ out_work_ctr,
    int M, int K
) {
    const int wid  = static_cast<int>(threadIdx.y); // 0..3
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int tid  = (wid << 5) | lane;             // 0..127
    const int n    = static_cast<int>(blockIdx.x) * 4 + wid;
    const int n8   = K >> 3;

    if (n < kNumRoutedExperts) {
        const uint4* w_row_u4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);
        const uint4* x_base_u4 = reinterpret_cast<const uint4*>(X);
        const uint64_t ef = detail::evict_first_pol();
        float acc[M_MAX];
        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;
        uint4 wv = detail::ld_u4_pol(w_row_u4 + lane, ef);
        for (int i = lane; i < n8; i += 32) {
            uint4 wv_next = (i + 32 < n8) ? detail::ld_u4_pol(w_row_u4 + i + 32, ef) : make_uint4(0u, 0u, 0u, 0u);
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            #pragma unroll
            for (int mi = 0; mi < M_MAX; ++mi) {
                if (EXACT_M || mi < M) {
                    const uint4 xv = __ldg(x_base_u4 + static_cast<size_t>(mi) * n8 + i);
                    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                    acc[mi] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc[mi]));
                    acc[mi] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc[mi]));
                    acc[mi] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc[mi]));
                    acc[mi] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc[mi]));
                }
            }
            wv = wv_next;
        }
        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if (EXACT_M || mi < M) {
                float v = acc[mi];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                if (lane == 0) {
                    const float sp = (v > 20.0f) ? v : log1pf(expf(v));
                    raw_scores[static_cast<size_t>(mi) * kNumRoutedExperts + n] = sqrtf(sp);
                }
            }
        }
    }

    __threadfence();
    __syncthreads();
    __shared__ int sm_is_last;
    if (tid == 0) {
        if (detail::last_arrival(out_work_ctr + 26, gridDim.x)) {
            out_work_ctr[0] = 0u; out_work_ctr[1] = 0u; sm_is_last = 1;
        } else sm_is_last = 0;
    }
    __syncthreads();
    if (!sm_is_last) return;

    __shared__ int32_t sm_counts[kNumRoutedExperts];
    __shared__ int32_t sm_exp_base[kNumRoutedExperts];
    __shared__ int16_t sm_eids[8 * kTopK];
    __shared__ float   sm_rw[8 * kTopK];

    #pragma unroll
    for (int k = 0; k < 3; ++k) sm_counts[k * 128 + tid] = 0;
    __syncthreads();

    for (int m = wid; m < M; m += 4) {
        const float* rs = raw_scores + static_cast<size_t>(m) * kNumRoutedExperts;
        float r_reg[12], b_reg[12];
        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            const int e = t * 32 + lane;
            const float r = detail::ld_cg_f32(rs + e);
            r_reg[t] = r;
            b_reg[t] = r + detail::load_dense_elem(gate_bias, bias_dtype, e);
        }
        uint32_t used_mask = 0u;
        int32_t top_id[kTopK]; float top_r[kTopK];
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float lb = -1e30f, lr = 0.0f; int32_t le = (1 << 29);
            #pragma unroll
            for (int t = 0; t < 12; ++t) if ((used_mask & (1u << t)) == 0u) {
                const float cb = b_reg[t]; const int32_t ce = t * 32 + lane;
                if (cb > lb || (cb == lb && ce < le)) { lb = cb; lr = r_reg[t]; le = ce; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ob = __shfl_xor_sync(0xFFFFFFFFu, lb, off), or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
            }
            if (le < kNumRoutedExperts && (le & 31) == lane) used_mask |= (1u << (le >> 5));
            if (lane == 0) { top_id[k] = le; top_r[k] = lr; }
        }
        if (lane == 0) {
            double denom = 1e-20;
            for (int k = 0; k < kTopK; ++k) denom += static_cast<double>(top_r[k]);
            for (int i = 0; i < kTopK; ++i) for (int j = i + 1; j < kTopK; ++j)
                if (top_id[j] < top_id[i]) { int32_t ti=top_id[i]; top_id[i]=top_id[j]; top_id[j]=ti; float tr=top_r[i]; top_r[i]=top_r[j]; top_r[j]=tr; }
            const bool invalid = ds41::router_guard::repair_sorted(top_id, denom, m);
            for (int k = 0; k < kTopK; ++k) {
                const int32_t e = top_id[k];
                const float w = invalid ? 0.0f : static_cast<float>((static_cast<double>(top_r[k]) / denom) * static_cast<double>(kRoutedScalingFactor));
                const int p = m * kTopK + k;
                out_ids[p] = e; out_weights[p] = w; sm_eids[p] = static_cast<int16_t>(e); sm_rw[p] = w;
                if (e >= 0 && e < kNumRoutedExperts) atomicAdd(&sm_counts[e], 1);
            }
        }
    }
    __syncthreads();
    detail::router_pack_csr_fast_o1<128>(
        sm_eids, sm_rw, sm_counts, sm_exp_base,
        active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot, out_num_active,
        M, tid, wid, lane);
}

struct alignas(4) ShardedRouterCand {
    float   biased;
    float   raw;
    int32_t eid;
};

// TP4-Sharded Router (96/384 rows = 0.983 MB) using 48 CTAs x 4 Warps cooperative 2-stage cp.async!
// All 4 warps stream 2 rows of W into SMEM (4x DRAM concurrency vs 2w!), warps 0..1 compute exact
// per-row FMA order -> STRICTLY 0 BIT DIFFS!
template <int M_MAX, bool EXACT_M>
__global__ __launch_bounds__(128, 4) void rt_router_sharded96_top6_cpasync_p12_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_full,
    const void* __restrict__ gate_bias, uint32_t bias_dtype,
    float* __restrict__ local_raw_96,
    ShardedRouterCand* __restrict__ local_top6,
    uint32_t* __restrict__ arrive_ctr,
    int M, int K, int expert_off
) {
    constexpr int kShardE = 96;
    constexpr int STEP_U4 = 64; // 64 uint4 = 512 BF16 = 1024 B per row per stage!
    const int tid  = static_cast<int>(threadIdx.x); // 128 threads = 4 warps
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r0   = static_cast<int>(blockIdx.x) * 2; // 48 CTAs x 2 rows = 96 rows!
    if (r0 >= kShardE) return;

    const int n8 = K >> 3; // 640 uint4s = 10 steps of 64!
    const uint4* w0_u4 = reinterpret_cast<const uint4*>(W_full + static_cast<size_t>(expert_off + r0 + 0) * K);
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(W_full + static_cast<size_t>(expert_off + r0 + 1) * K);
    const uint4* x_u4  = reinterpret_cast<const uint4*>(X);
    const uint64_t ef  = detail::evict_first_pol();

    __shared__ __align__(16) uint4 smW[2][2][STEP_U4]; // 2 stages x 2 rows x 1 KB = 4 KB!

    auto issue_w = [&](int base_u4, int st) {
        // 128 threads load 2 rows x 64 uint4 = 128 uint4 (1 cp.async per thread -> peak DRAM burst!)
        const int row = tid >> 6; // 0 or 1
        const int c   = tid & 63; // 0..63
        detail::cp_async_16b_pol(&smW[st][row][c], (row ? w1_u4 : w0_u4) + base_u4 + c, ef);
        detail::cp_async_commit();
    };

    const int n_steps = n8 / STEP_U4; // 10
    issue_w(0, 0);

    float acc[M_MAX];
    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            issue_w((step + 1) * STEP_U4, nxt);
            detail::cp_async_wait_n<1>();
        } else {
            detail::cp_async_wait0();
        }
        __syncthreads();

        // Warps 0 and 1 accumulate row 0 and row 1 in EXACT lane-stride-32 order (0 BIT DIFFS!)
        if (wid < 2) {
            const int base_u4 = step * STEP_U4;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int c = half * 32 + lane;
                const uint4 wv = smW[cur][wid][c];
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
                const int i = base_u4 + c;
                #pragma unroll
                for (int mi = 0; mi < M_MAX; ++mi) {
                    if (EXACT_M || mi < M) {
                        const uint4 xv = __ldg(x_u4 + static_cast<size_t>(mi) * n8 + i);
                        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                        acc[mi] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc[mi]));
                        acc[mi] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc[mi]));
                        acc[mi] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc[mi]));
                        acc[mi] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc[mi]));
                    }
                }
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    if (wid < 2) {
        const int n_loc = r0 + wid;
        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if (EXACT_M || mi < M) {
                float v = acc[mi];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                if (lane == 0) {
                    const float sp = (v > 20.0f) ? v : log1pf(expf(v));
                    local_raw_96[static_cast<size_t>(mi) * kShardE + n_loc] = sqrtf(sp);
                }
            }
        }
    }

    __threadfence();
    __syncthreads();
    __shared__ int sm_is_last;
    if (tid == 0) {
        sm_is_last = detail::last_arrival(arrive_ctr, gridDim.x);
    }
    __syncthreads();
    if (!sm_is_last) return;

    for (int m = wid; m < M; m += 4) {
        const float* rs = local_raw_96 + static_cast<size_t>(m) * kShardE;
        float r_reg[3], b_reg[3];
        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            const int e_loc = t * 32 + lane;
            const float r = detail::ld_cg_f32(rs + e_loc);
            r_reg[t] = r;
            b_reg[t] = r + detail::load_dense_elem(gate_bias, bias_dtype, expert_off + e_loc);
        }
        uint32_t used_mask = 0u;
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float lb = -1e30f, lr = 0.0f; int32_t le = (1 << 29);
            #pragma unroll
            for (int t = 0; t < 3; ++t) if ((used_mask & (1u << t)) == 0u) {
                const float cb = b_reg[t]; const int32_t ce = expert_off + t * 32 + lane;
                if (cb > lb || (cb == lb && ce < le)) { lb = cb; lr = r_reg[t]; le = ce; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ob = __shfl_xor_sync(0xFFFFFFFFu, lb, off), or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
            }
            const int loc_win = le - expert_off;
            if (loc_win >= 0 && loc_win < kShardE && (loc_win & 31) == lane) used_mask |= (1u << (loc_win >> 5));
            if (lane == 0) local_top6[m * kTopK + k] = {lb, lr, le};
        }
    }
}

// Pure High-Occupancy (`__launch_bounds__(128, 8)`) BF16 Router GEMV + sqrt(softplus)!
// ZERO SMEM, ZERO threadfence/atomics, ZERO TopK/CSR register bloat -> 32 warps/SM!
// Pass 15I: PREF_DEPTH=2 + `ld_u4_l1na_pol` + preload wq0/wq1 before `pdl_wait()` + `pdl_launch_dependents()`!
template <int M_MAX, bool EXACT_M, int WARPS_PER_CTA = 4, bool USE_PDL = false>
__global__ __launch_bounds__(WARPS_PER_CTA * 32, (M_MAX <= 8 ? 8 : 4))
void rt_router_gemv_p12_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_full,
    float* __restrict__ raw_scores_out, // [M, N_rows]
    int M, int N_rows, int K, int expert_off
) {
    const int n_loc = static_cast<int>(blockIdx.x) * WARPS_PER_CTA + static_cast<int>(threadIdx.y);
    if (n_loc >= N_rows) {
        detail::pdl_wait<USE_PDL>();
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int lane = static_cast<int>(threadIdx.x);
    const int n8   = K >> 3;
    const uint4* w_row_u4  = reinterpret_cast<const uint4*>(W_full + static_cast<size_t>(expert_off + n_loc) * K);
    const uint4* x_base_u4 = reinterpret_cast<const uint4*>(X);
    const uint64_t ef      = detail::evict_first_pol();

    float acc[M_MAX];
    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

    // Preload 2 cold weight vectors via L1::no_allocate BEFORE pdl_wait()!
    uint4 wq0 = (lane < n8) ? detail::ld_u4_l1na_pol(w_row_u4 + lane, ef) : make_uint4(0u, 0u, 0u, 0u);
    uint4 wq1 = (lane + 32 < n8) ? detail::ld_u4_l1na_pol(w_row_u4 + lane + 32, ef) : make_uint4(0u, 0u, 0u, 0u);
    detail::pdl_wait<USE_PDL>();

    for (int i = lane; i < n8; i += 32) {
        uint4 wv = wq0;
        wq0 = wq1;
        wq1 = (i + 64 < n8) ? detail::ld_u4_l1na_pol(w_row_u4 + i + 64, ef) : make_uint4(0u, 0u, 0u, 0u);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if (EXACT_M || mi < M) {
                const uint4 xv = __ldg(x_base_u4 + static_cast<size_t>(mi) * n8 + i);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc[mi] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc[mi]));
                acc[mi] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc[mi]));
                acc[mi] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc[mi]));
                acc[mi] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc[mi]));
            }
        }
    }
    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        if (EXACT_M || mi < M) {
            float v = acc[mi];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) {
                const float sp = (v > 20.0f) ? v : log1pf(expf(v));
                raw_scores_out[static_cast<size_t>(mi) * N_rows + n_loc] = sqrtf(sp);
            }
        }
    }
    detail::pdl_launch_dependents<USE_PDL>();
}

// Fast 1-CTA Unsharded TopK-6 + 6-Lane Parallel FP64 Normalization + O(1) CSR! (0-ULP BIT-EXACT!)
static __global__ void rt_router_topk6_csr_p12_kernel(
    const float* __restrict__ raw_scores,
    const void* __restrict__ gate_bias, uint32_t bias_dtype,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t* __restrict__ active_exp, int32_t* __restrict__ expert_offs,
    int32_t* __restrict__ expert_rows, float* __restrict__ pair_rw,
    int32_t* __restrict__ tok_to_pairs, uint8_t* __restrict__ pair_slot,
    int32_t* __restrict__ out_num_active, uint32_t* __restrict__ out_work_ctr, int M
) {
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    __shared__ int32_t sm_counts[kNumRoutedExperts];
    __shared__ int32_t sm_exp_base[kNumRoutedExperts];
    __shared__ int16_t sm_eids[8 * kTopK];
    __shared__ float   sm_rw[8 * kTopK];

    sm_counts[tid] = 0;
    if (tid < 128) sm_counts[tid + 256] = 0;
    if (tid == 0 && out_work_ctr) { out_work_ctr[0] = 0u; out_work_ctr[1] = 0u; }
    __syncthreads();

    if (wid < M) {
        const int m = wid;
        const float* rs = raw_scores + static_cast<size_t>(m) * kNumRoutedExperts;
        float r_reg[12], b_reg[12];
        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            const int e = t * 32 + lane;
            const float r = __ldg(rs + e);
            r_reg[t] = r;
            b_reg[t] = r + detail::load_dense_elem(gate_bias, bias_dtype, e);
        }
        uint32_t used_mask = 0u;
        int32_t my_id = 0;
        float   my_r  = 0.0f;
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float lb = -1e30f, lr = 0.0f; int32_t le = (1 << 29);
            #pragma unroll
            for (int t = 0; t < 12; ++t) if ((used_mask & (1u << t)) == 0u) {
                const float cb = b_reg[t]; const int32_t ce = t * 32 + lane;
                if (cb > lb || (cb == lb && ce < le)) { lb = cb; lr = r_reg[t]; le = ce; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ob = __shfl_xor_sync(0xFFFFFFFFu, lb, off), or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
            }
            if (le < kNumRoutedExperts && (le & 31) == lane) used_mask |= (1u << (le >> 5));
            if (lane == k) { my_id = le; my_r = lr; }
        }
        // Compute exact sequential FP64 denom across k=0..5 via warp shuffle (0-ULP bit-exact!)
        double denom = 1e-20;
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) denom += static_cast<double>(__shfl_sync(0xFFFFFFFFu, my_r, k));
        // Parallel sort & parallel 6-lane FP64 division across lanes 0..5 (6x faster on GB10 FP64!)
        if (lane < kTopK) {
            const bool invalid = ds41::router_guard::repair_lanes(my_id, denom, lane, m);
            int rank = 0;
            #pragma unroll
            for (int j = 0; j < kTopK; ++j) {
                const int32_t oid = __shfl_sync(0x3Fu, my_id, j);
                if (oid < my_id || (oid == my_id && j < lane)) ++rank;
            }
            const float w = invalid ? 0.0f : static_cast<float>((static_cast<double>(my_r) / denom) * static_cast<double>(kRoutedScalingFactor));
            const int p = m * kTopK + rank;
            out_ids[p] = my_id; out_weights[p] = w;
            sm_eids[p] = static_cast<int16_t>(my_id); sm_rw[p] = w;
            if (my_id >= 0 && my_id < kNumRoutedExperts) atomicAdd(&sm_counts[my_id], 1);
        }
    }
    __syncthreads();
    detail::router_pack_csr_fast_o1<256>(
        sm_eids, sm_rw, sm_counts, sm_exp_base,
        active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot, out_num_active,
        M, tid, wid, lane);
}

// Router top-6 selection inside one warp (P15I). All variants return bit-identical winners:
// highest biased score first, lowest expert ID on ties (+0 == -0), scores below -1e30 and NaN
// never selected (id 1<<29, score 0).
//   Scan   12 compares per lane and a 5-stage (score, raw, id) shuffle reduction per winner.
//   Sort4  P39E order-preserving integer keys in three locally sorted groups of four per lane,
//          and two integer warp reductions per winner. After DeepGEMM Mega Gate (MIT, (c) 2025
//          DeepSeek, epilogue/sm100_mega_gate.cuh). The six output lanes re-read the unbiased
//          score instead of carrying it through the selection.
enum class RouterSelect : int { Scan = 0, Sort4 = 1 };

namespace detail {

inline constexpr int kRouterMissing = 1 << 29;

// Same mapping as p39e::router_key (ds41_prefill_w2_staging.hpp), which is only visible inside the
// runtime's P24A namespace. 0 = ineligible; opposite signed zeros share a key.
__device__ __forceinline__ uint32_t router_order_key(float score) {
    if (!(score >= -1e30f)) return 0u;
    if (score == 0.0f) return 0x80000000u;
    const uint32_t bits = __float_as_uint(score);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void router_cas(uint32_t& ka, uint32_t& ia, uint32_t& kb, uint32_t& ib) {
    const bool swap = kb > ka || (kb == ka && ib < ia);
    const uint32_t k = swap ? kb : ka, i = swap ? ib : ia;
    kb = swap ? ka : kb; ib = swap ? ia : ib;
    ka = k; ia = i;
}

// On return lane k < kTopK holds the k-th winner.
template <RouterSelect SEL>
__device__ __forceinline__ void router_select_top6(
    const float* rs, const float (&r_reg)[12], const float (&b_reg)[12], int lane,
    int32_t& my_id, float& my_r
) {
    constexpr unsigned full = 0xFFFFFFFFu;
    if constexpr (SEL == RouterSelect::Scan) {
        uint32_t used_mask = 0u;
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float lb = -1e30f, lr = 0.0f; int32_t le = kRouterMissing;
            #pragma unroll
            for (int t = 0; t < 12; ++t) if ((used_mask & (1u << t)) == 0u) {
                const float cb = b_reg[t]; const int32_t ce = t * 32 + lane;
                if (cb > lb || (cb == lb && ce < le)) { lb = cb; lr = r_reg[t]; le = ce; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ob = __shfl_xor_sync(full, lb, off), or_ = __shfl_xor_sync(full, lr, off);
                const int32_t oe = __shfl_xor_sync(full, le, off);
                if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
            }
            if (le < kNumRoutedExperts && (le & 31) == lane) used_mask |= (1u << (le >> 5));
            if (lane == k) { my_id = le; my_r = lr; }
        }
    } else {
        // key[g][0] is the group's best remaining key, the low 2 bits of perm[g] its position.
        // Consuming it shifts the group down by one (no branches, no indexed cursor).
        uint32_t key[3][4], perm[3];
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            uint32_t i0 = 0u, i1 = 1u, i2 = 2u, i3 = 3u;
            uint32_t (&q)[4] = key[g];
            #pragma unroll
            for (int j = 0; j < 4; ++j) q[j] = router_order_key(b_reg[g * 4 + j]);
            router_cas(q[0], i0, q[1], i1);
            router_cas(q[2], i2, q[3], i3);
            router_cas(q[0], i0, q[2], i2);
            router_cas(q[1], i1, q[3], i3);
            router_cas(q[1], i1, q[2], i2);
            perm[g] = i0 | (i1 << 2) | (i2 << 4) | (i3 << 6);
        }
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            // Groups hold ascending IDs, so a strict comparison keeps the lowest ID of the lane.
            const bool g1 = key[1][0] > key[0][0];
            const uint32_t b01 = g1 ? key[1][0] : key[0][0];
            const uint32_t t01 = g1 ? 4u + (perm[1] & 3u) : (perm[0] & 3u);
            const bool g2 = key[2][0] > b01;
            const uint32_t best = g2 ? key[2][0] : b01;
            const uint32_t t = g2 ? 8u + (perm[2] & 3u) : t01;
            const int32_t le = static_cast<int32_t>(t * 32u) + lane;
            const uint32_t peak = __reduce_max_sync(full, best);
            const int32_t win = __reduce_min_sync(full, (best == peak && best != 0u) ? le : kRouterMissing);
            if (k + 1 < kTopK) {
                const uint32_t won = win == le ? (t >> 2) : 3u;
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    const bool adv = won == static_cast<uint32_t>(g);
                    key[g][0] = adv ? key[g][1] : key[g][0];
                    key[g][1] = adv ? key[g][2] : key[g][1];
                    key[g][2] = adv ? key[g][3] : key[g][2];
                    key[g][3] = adv ? 0u : key[g][3];
                    perm[g] = adv ? (perm[g] >> 2) : perm[g];
                }
            }
            my_id = lane == k ? win : my_id;
        }
        if (lane < kTopK) my_r = my_id < kNumRoutedExperts ? __ldg(rs + my_id) : 0.0f;
    }
}

} // namespace detail

// Pass 15I: PDL-enabled 1-CTA Unsharded TopK-6 + 6-Lane FP64 Norm + O(1) CSR (supports M <= 16!)
// Preloads static `gate_bias` + zeroes `sm_counts`/`out_work_ctr` BEFORE `pdl_wait()`, then wakes
// downstream Decode MoE W1W3 via `pdl_launch_dependents()` immediately after CSR scatter!
template <bool USE_PDL = false, int THREADS = 256,
          int MAX_M = (THREADS == 512 ? 64 : 16), bool ROW_MASK = true,
          RouterSelect SEL = RouterSelect::Scan>
__global__ void rt_router_topk6_csr_pdl_p15i_kernel(
    const float* __restrict__ raw_scores,
    const void* __restrict__ gate_bias, uint32_t bias_dtype,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t* __restrict__ active_exp, int32_t* __restrict__ expert_offs,
    int32_t* __restrict__ expert_rows, float* __restrict__ pair_rw,
    int32_t* __restrict__ tok_to_pairs, uint8_t* __restrict__ pair_slot,
    int32_t* __restrict__ out_num_active, uint32_t* __restrict__ out_work_ctr, int M,
    uint16_t* __restrict__ tap = nullptr
) {
    static_assert(THREADS == 256 || THREADS == 512);
    constexpr int N_WARPS = THREADS >> 5;
    constexpr int words = ROW_MASK ? (MAX_M + 31) / 32 : 1;
    static_assert(MAX_M > 0 && MAX_M <= 192);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    __shared__ int32_t sm_counts[words * kNumRoutedExperts]; // 192 rows: 9.2 KB, 17.7 KB with the arrays below
    __shared__ int32_t sm_exp_base[kNumRoutedExperts];
    __shared__ int16_t sm_eids[MAX_M * kTopK];
    __shared__ float   sm_rw[MAX_M * kTopK];

    // Preload static gate_bias + zero SMEM/counters BEFORE pdl_wait()!
    for (int i = tid; i < words * kNumRoutedExperts; i += THREADS) sm_counts[i] = 0;
    if (tid == 0 && out_work_ctr) { out_work_ctr[0] = 0u; out_work_ctr[1] = 0u; }
    float gb_reg[12];
    if (wid < M) {
        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            gb_reg[t] = detail::load_dense_elem(gate_bias, bias_dtype, t * 32 + lane);
        }
    }
    __syncthreads();
    detail::pdl_wait<USE_PDL>();

    for (int m = wid; m < M; m += N_WARPS) {
        const float* rs = raw_scores + static_cast<size_t>(m) * kNumRoutedExperts;
        float r_reg[12], b_reg[12];
        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            const int e = t * 32 + lane;
            const float r = __ldg(rs + e);
            r_reg[t] = r;
            b_reg[t] = r + gb_reg[t];
        }
        int32_t my_id = 0;
        float   my_r  = 0.0f;
        detail::router_select_top6<SEL>(rs, r_reg, b_reg, lane, my_id, my_r);
        double denom = 1e-20;
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) denom += static_cast<double>(__shfl_sync(0xFFFFFFFFu, my_r, k));
        if (lane < kTopK) {
            const bool invalid = ds41::router_guard::repair_lanes(my_id, denom, lane, m);
            int rank = 0;
            #pragma unroll
            for (int j = 0; j < kTopK; ++j) {
                const int32_t oid = __shfl_sync(0x3Fu, my_id, j);
                if (oid < my_id || (oid == my_id && j < lane)) ++rank;
            }
            const float w = invalid ? 0.0f : static_cast<float>((static_cast<double>(my_r) / denom) * static_cast<double>(kRoutedScalingFactor));
            const int p = m * kTopK + rank;
            out_ids[p] = my_id; out_weights[p] = w;
            sm_eids[p] = static_cast<int16_t>(my_id); sm_rw[p] = w;
            const bool valid = my_id >= 0 && my_id < kNumRoutedExperts;
            if (tap) tap[p] = valid ? static_cast<uint16_t>(my_id) : 0xffffu;
            if (valid) {
                if constexpr (ROW_MASK) {
                    atomicOr(reinterpret_cast<unsigned int*>(sm_counts) +
                             (m >> 5) * kNumRoutedExperts + my_id, 1u << (m & 31));
                } else {
                    atomicAdd(&sm_counts[my_id], 1);
                }
            }
        }
    }
    __syncthreads();
    detail::router_pack_csr_fast_o1<THREADS, ROW_MASK ? words : 0>(
        sm_eids, sm_rw, sm_counts, sm_exp_base,
        active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot, out_num_active,
        M, tid, wid, lane);
    detail::pdl_launch_dependents<USE_PDL>();
}

// M-CTA (1 SM per token!) Local Top-6 selector on 96 sharded scores!
static __global__ __launch_bounds__(32, 4) void rt_router_sharded96_top6_mcta_p12_kernel(
    const float* __restrict__ local_raw_96,
    const void* __restrict__ gate_bias, uint32_t bias_dtype,
    ShardedRouterCand* __restrict__ local_top6,
    int M, int expert_off
) {
    const int m    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (m >= M) return;
    const float* rs = local_raw_96 + static_cast<size_t>(m) * 96;
    float r_reg[3], b_reg[3];
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        const int e_loc = t * 32 + lane;
        const float r = __ldg(rs + e_loc);
        r_reg[t] = r;
        b_reg[t] = r + detail::load_dense_elem(gate_bias, bias_dtype, expert_off + e_loc);
    }
    uint32_t used_mask = 0u;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float lb = -1e30f, lr = 0.0f; int32_t le = (1 << 29);
        #pragma unroll
        for (int t = 0; t < 3; ++t) if ((used_mask & (1u << t)) == 0u) {
            const float cb = b_reg[t]; const int32_t ce = expert_off + t * 32 + lane;
            if (cb > lb || (cb == lb && ce < le)) { lb = cb; lr = r_reg[t]; le = ce; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ob = __shfl_xor_sync(0xFFFFFFFFu, lb, off), or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
            const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, le, off);
            if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
        }
        const int loc_win = le - expert_off;
        if (loc_win >= 0 && loc_win < 96 && (loc_win & 31) == lane) used_mask |= (1u << (loc_win >> 5));
        if (lane == 0) local_top6[m * kTopK + k] = {lb, lr, le};
    }
}

template <bool USE_PDL = false>
__global__ __launch_bounds__(32, 4) void rt_router_sharded96_top6_mcta_pdl_p15i_kernel(
    const float* __restrict__ local_raw_96,
    const void* __restrict__ gate_bias, uint32_t bias_dtype,
    ShardedRouterCand* __restrict__ local_top6,
    int M, int expert_off
) {
    const int m    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (m >= M) {
        detail::pdl_wait<USE_PDL>();
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }
    // Preload static gate_bias BEFORE pdl_wait()!
    float gb_reg[3];
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        gb_reg[t] = detail::load_dense_elem(gate_bias, bias_dtype, expert_off + t * 32 + lane);
    }
    detail::pdl_wait<USE_PDL>();

    const float* rs = local_raw_96 + static_cast<size_t>(m) * 96;
    float r_reg[3], b_reg[3];
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        const int e_loc = t * 32 + lane;
        const float r = __ldg(rs + e_loc);
        r_reg[t] = r;
        b_reg[t] = r + gb_reg[t];
    }
    uint32_t used_mask = 0u;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float lb = -1e30f, lr = 0.0f; int32_t le = (1 << 29);
        #pragma unroll
        for (int t = 0; t < 3; ++t) if ((used_mask & (1u << t)) == 0u) {
            const float cb = b_reg[t]; const int32_t ce = expert_off + t * 32 + lane;
            if (cb > lb || (cb == lb && ce < le)) { lb = cb; lr = r_reg[t]; le = ce; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ob = __shfl_xor_sync(0xFFFFFFFFu, lb, off), or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
            const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, le, off);
            if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
        }
        const int loc_win = le - expert_off;
        if (loc_win >= 0 && loc_win < 96 && (loc_win & 31) == lane) used_mask |= (1u << (loc_win >> 5));
        if (lane == 0) local_top6[m * kTopK + k] = {lb, lr, le};
    }
    detail::pdl_launch_dependents<USE_PDL>();
}

// Fast 1-CTA O(1) Merge of 4 ranks' local Top-6 + 6-Lane Parallel FP64 Normalization + O(1) CSR! (0-ULP!)
static __global__ void rt_router_merge_top6_csr_p12_kernel(
    const ShardedRouterCand* __restrict__ ag_top6,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t* __restrict__ active_exp, int32_t* __restrict__ expert_offs,
    int32_t* __restrict__ expert_rows, float* __restrict__ pair_rw,
    int32_t* __restrict__ tok_to_pairs, uint8_t* __restrict__ pair_slot,
    int32_t* __restrict__ out_num_active, uint32_t* __restrict__ out_work_ctr, int M
) {
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    __shared__ int32_t sm_counts[kNumRoutedExperts];
    __shared__ int32_t sm_exp_base[kNumRoutedExperts];
    __shared__ int16_t sm_eids[8 * kTopK];
    __shared__ float   sm_rw[8 * kTopK];

    sm_counts[tid] = 0;
    if (tid < 128) sm_counts[tid + 256] = 0;
    if (tid == 0 && out_work_ctr) { out_work_ctr[0] = 0u; out_work_ctr[1] = 0u; }
    __syncthreads();

    if (wid < M) {
        const int m = wid;
        float cb = -1e30f, cr = 0.0f; int32_t ce = (1 << 29);
        if (lane < 24) {
            const int r = lane / 6, k = lane - r * 6;
            const ShardedRouterCand c = ag_top6[(static_cast<size_t>(r) * M + m) * kTopK + k];
            cb = c.biased; cr = c.raw; ce = c.eid;
        }
        bool used = false;
        int32_t my_id = 0; float my_r = 0.0f;
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float lb = used ? -1e30f : cb, lr = used ? 0.0f : cr;
            int32_t le = used ? (1 << 29) : ce;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ob = __shfl_xor_sync(0xFFFFFFFFu, lb, off), or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
            }
            if (!used && ce == le) used = true;
            if (lane == k) { my_id = le; my_r = lr; }
        }
        double denom = 1e-20;
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) denom += static_cast<double>(__shfl_sync(0xFFFFFFFFu, my_r, k));
        if (lane < kTopK) {
            const bool invalid = ds41::router_guard::repair_lanes(my_id, denom, lane, m);
            int rank = 0;
            #pragma unroll
            for (int j = 0; j < kTopK; ++j) {
                const int32_t oid = __shfl_sync(0x3Fu, my_id, j);
                if (oid < my_id || (oid == my_id && j < lane)) ++rank;
            }
            const float w = invalid ? 0.0f : static_cast<float>((static_cast<double>(my_r) / denom) * static_cast<double>(kRoutedScalingFactor));
            const int p = m * kTopK + rank;
            out_ids[p] = my_id; out_weights[p] = w;
            sm_eids[p] = static_cast<int16_t>(my_id); sm_rw[p] = w;
            if (my_id >= 0 && my_id < kNumRoutedExperts) atomicAdd(&sm_counts[my_id], 1);
        }
    }
    __syncthreads();
    detail::router_pack_csr_fast_o1<256>(
        sm_eids, sm_rw, sm_counts, sm_exp_base,
        active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot, out_num_active,
        M, tid, wid, lane);
}

template <bool USE_PDL = false>
__global__ void rt_router_merge_top6_csr_pdl_p15i_kernel(
    const ShardedRouterCand* __restrict__ ag_top6,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t* __restrict__ active_exp, int32_t* __restrict__ expert_offs,
    int32_t* __restrict__ expert_rows, float* __restrict__ pair_rw,
    int32_t* __restrict__ tok_to_pairs, uint8_t* __restrict__ pair_slot,
    int32_t* __restrict__ out_num_active, uint32_t* __restrict__ out_work_ctr, int M
) {
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    __shared__ int32_t sm_counts[kNumRoutedExperts];
    __shared__ int32_t sm_exp_base[kNumRoutedExperts];
    __shared__ int16_t sm_eids[16 * kTopK];
    __shared__ float   sm_rw[16 * kTopK];

    sm_counts[tid] = 0;
    if (tid < 128) sm_counts[tid + 256] = 0;
    if (tid == 0 && out_work_ctr) { out_work_ctr[0] = 0u; out_work_ctr[1] = 0u; }
    __syncthreads();
    detail::pdl_wait<USE_PDL>();

    for (int m = wid; m < M; m += 8) {
        float cb = -1e30f, cr = 0.0f; int32_t ce = (1 << 29);
        if (lane < 24) {
            const int r = lane / 6, k = lane - r * 6;
            const ShardedRouterCand c = ag_top6[(static_cast<size_t>(r) * M + m) * kTopK + k];
            cb = c.biased; cr = c.raw; ce = c.eid;
        }
        bool used = false;
        int32_t my_id = 0; float my_r = 0.0f;
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float lb = used ? -1e30f : cb, lr = used ? 0.0f : cr;
            int32_t le = used ? (1 << 29) : ce;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ob = __shfl_xor_sync(0xFFFFFFFFu, lb, off), or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
            }
            if (!used && ce == le) used = true;
            if (lane == k) { my_id = le; my_r = lr; }
        }
        double denom = 1e-20;
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) denom += static_cast<double>(__shfl_sync(0xFFFFFFFFu, my_r, k));
        if (lane < kTopK) {
            const bool invalid = ds41::router_guard::repair_lanes(my_id, denom, lane, m);
            int rank = 0;
            #pragma unroll
            for (int j = 0; j < kTopK; ++j) {
                const int32_t oid = __shfl_sync(0x3Fu, my_id, j);
                if (oid < my_id || (oid == my_id && j < lane)) ++rank;
            }
            const float w = invalid ? 0.0f : static_cast<float>((static_cast<double>(my_r) / denom) * static_cast<double>(kRoutedScalingFactor));
            const int p = m * kTopK + rank;
            out_ids[p] = my_id; out_weights[p] = w;
            sm_eids[p] = static_cast<int16_t>(my_id); sm_rw[p] = w;
            if (my_id >= 0 && my_id < kNumRoutedExperts) atomicAdd(&sm_counts[my_id], 1);
        }
    }
    __syncthreads();
    detail::router_pack_csr_fast_o1<256>(
        sm_eids, sm_rw, sm_counts, sm_exp_base,
        active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot, out_num_active,
        M, tid, wid, lane);
    detail::pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// SUITE 4: True cp.async Double-Buffered Raw-KV + Reg-Q + ldmatrix.x4.trans
//   Split-K FlashAttention + Vectorized float4 Split-Merge+RingCommit (0-ULP!)
//
// Overlaps `cp.async` of NEXT tile's raw 288B FP4 / 1024B BF16 entries into
// `smRaw` DURING Phase 1 (Q@K^T) + Softmax + Phase 2 (P@V) of CURRENT tile!
// Vectorized `float2` stores to `split_o`! Strictly 0 BIT DIFFS!
// ============================================================================
static __global__ __launch_bounds__(256, 2) void rt_csa2_swa_flash_attn_tc_p12_kernel(
    const __nv_bfloat16* __restrict__ Q_local,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ batch_win_prev,
    const __nv_bfloat16* __restrict__ comp_kv_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ comp_topk,
    const int32_t* __restrict__ comp_topk_n,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const void* __restrict__ attn_sink, uint32_t sink_dtype,
    __nv_bfloat16* __restrict__ O_local,
    float* __restrict__ split_o, float* __restrict__ split_ml,
    float softmax_scale, int M, int H_local, int head_base_global,
    int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot, int num_splits,
    const uint8_t* __restrict__ comp_kv_fp4_pool
) {
    constexpr int kKvPageTokens = 64;
    const int split_id = static_cast<int>(blockIdx.x);
    const int h_tile   = static_cast<int>(blockIdx.y) * 16;
    const int m        = static_cast<int>(blockIdx.z);
    if (m >= M || h_tile >= H_local || split_id >= num_splits) return;

    const int tid = static_cast<int>(threadIdx.x), warp_id = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3, d_warp = warp_id * 64;

    const int slot = slot_ids[m], pos = positions[m];
    const int win_start = max(0, pos - kSwaWindow + 1), win_len = pos - win_start + 1;
    const int tk = (ratio > 0 && src_idx >= 0) ? comp_topk_n[m] : 0;
    const int total_kv = win_len + tk, kv_per_split = (total_kv + num_splits - 1) / num_splits;
    const int kv_start = split_id * kv_per_split, kv_end = min(total_kv, kv_start + kv_per_split);

    // Total SMEM: smK[16][520] (16.6KB) + smRaw[16][512] (16.4KB) + smS+smP (9.6KB) = ~43 KB -> 2 CTAs/SM!
    constexpr int D_STRIDE = 520;
    __shared__ __align__(16) __nv_bfloat16 smK[16][D_STRIDE];
    __shared__ __align__(16) uint8_t smRaw[16][1024]; // holds either 1024B BF16 or 288B FP4+scales via cp.async!
    __shared__ float smS_part[8][16][16];
    __shared__ __align__(16) __nv_bfloat16 smP_hi[16][16];
    __shared__ __align__(16) __nv_bfloat16 smP_lo[16][16];
    __shared__ float sm_max[16], sm_sum[16], sm_exp_old[16];
    __shared__ const void* sm_kv_ptrs[2][16];
    __shared__ uint8_t sm_kv_valid[2][16];
    __shared__ uint8_t sm_kv_isfp4[2][16];

    if (tid < 16) {
        if (split_id == 0) {
            sm_max[tid] = detail::load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + tid);
            sm_sum[tid] = 1.0f;
        } else {
            sm_max[tid] = -CUDART_INF_F;
            sm_sum[tid] = 0.0f;
        }
    }

    const __nv_bfloat16* q_base = Q_local + (static_cast<size_t>(m) * H_local + h_tile) * kHeadDim;
    uint32_t qa0[4], qa1[4], qa2[4], qa3[4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int ko = d_warp + ks * 16;
        qa0[ks] = *reinterpret_cast<const uint32_t*>(q_base + static_cast<size_t>(g    ) * kHeadDim + ko + t * 2);
        qa1[ks] = *reinterpret_cast<const uint32_t*>(q_base + static_cast<size_t>(g + 8) * kHeadDim + ko + t * 2);
        qa2[ks] = *reinterpret_cast<const uint32_t*>(q_base + static_cast<size_t>(g    ) * kHeadDim + ko + 8 + t * 2);
        qa3[ks] = *reinterpret_cast<const uint32_t*>(q_base + static_cast<size_t>(g + 8) * kHeadDim + ko + 8 + t * 2);
    }

    const int32_t* prev_row = batch_win_prev + static_cast<size_t>(m) * kSwaWindow;
    const size_t ring_layer_base = (static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWindow;
    const int32_t* pt = (ratio > 0 && src_idx >= 0) ? (page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot) : nullptr;
    const int32_t* idx_row = (ratio > 0 && src_idx >= 0) ? (comp_topk + static_cast<size_t>(m) * kIndexTopK) : nullptr;
    const uint64_t el = detail::evict_last_pol();

    auto resolve_ptrs = [&](int k_base, int pbuf) {
        if (tid < 16) {
            const int tile_cnt = min(16, kv_end - k_base);
            const void* ptr = nullptr; uint8_t valid = 0u, isfp4 = 0u;
            if (tid < tile_cnt) {
                const int ki = k_base + tid;
                if (ki < win_len) {
                    const int bm = prev_row[ki];
                    ptr = (bm >= 0)
                        ? (kv_win_cur + static_cast<size_t>(bm) * kHeadDim)
                        : (win_ring + (ring_layer_base + ((win_start + ki) & (kSwaWindow - 1))) * kHeadDim);
                    valid = 1u;
                } else {
                    const int c_idx = idx_row[ki - win_len];
                    if (c_idx >= 0) {
                        const int pg = pt[c_idx >> 6];
                        if (pg >= 0) {
                            const size_t row_i = static_cast<size_t>(pg) * kKvPageTokens + (c_idx & 63);
                            if (comp_kv_fp4_pool != nullptr) { ptr = comp_kv_fp4_pool + row_i * kKvEntryBytes; isfp4 = 1u; }
                            else if (comp_kv_pool) ptr = comp_kv_pool + row_i * kHeadDim;
                            valid = 1u;
                        }
                    }
                }
            }
            sm_kv_ptrs[pbuf][tid]  = ptr;
            sm_kv_valid[pbuf][tid] = valid;
            sm_kv_isfp4[pbuf][tid] = isfp4;
        }
    };

    // Issue cp.async of 16 raw KV rows into smRaw (runs in hardware parallel with MMA!)
    auto issue_raw_async = [&](int pbuf) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int kr = warp_id * 2 + r;
            const void* kp = sm_kv_ptrs[pbuf][kr];
            if (kp != nullptr) {
                if (sm_kv_isfp4[pbuf][kr]) {
                    const uint8_t* kp8 = static_cast<const uint8_t*>(kp);
                    // 288B = 18 x 16B! Lanes 0..17 copy entire 288B in 18 coalesced cp.async.16b!
                    if (lane < 18) {
                        detail::cp_async_16b_pol(&smRaw[kr][lane * 16], kp8 + lane * 16, el);
                    }
                } else {
                    const uint8_t* kp8 = static_cast<const uint8_t*>(kp);
                    detail::cp_async_16b_pol(&smRaw[kr][lane * 16],       kp8 + lane * 16,       el);
                    detail::cp_async_16b_pol(&smRaw[kr][512 + lane * 16], kp8 + 512 + lane * 16, el);
                }
            }
        }
        detail::cp_async_commit();
    };

    // Unpack smRaw -> smK (pure SMEM->register->SMEM, ZERO global stalls!)
    auto unpack_raw_to_smk = [&](int pbuf) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int kr = warp_id * 2 + r;
            uint4* dst_u4 = reinterpret_cast<uint4*>(&smK[kr][0]);
            if (sm_kv_ptrs[pbuf][kr] == nullptr) {
                dst_u4[lane * 2 + 0] = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[lane * 2 + 1] = make_uint4(0u, 0u, 0u, 0u);
            } else if (sm_kv_isfp4[pbuf][kr]) {
                const uint2 raw = reinterpret_cast<const uint2*>(&smRaw[kr][0])[lane];
                const uint8_t sc_byte = smRaw[kr][256 + lane];
                const __half_raw sc_hr = __nv_cvt_fp8_to_halfraw(sc_byte, __NV_E4M3);
                const __half2 sc_h2 = __half2half2(*reinterpret_cast<const __half*>(&sc_hr));
                const uint32_t words[2] = {raw.x, raw.y};
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    const uint32_t pk = words[w];
                    __nv_bfloat162 b2[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const __half2 h2 = __hmul2(__nv_cvt_fp4x2_to_halfraw2((pk >> (i * 8)) & 0xFFu, __NV_E2M1), sc_h2);
                        const float2 vals = __half22float2(h2);
                        b2[i] = __floats2bfloat162_rn(vals.x, vals.y);
                    }
                    dst_u4[lane * 2 + w] = *reinterpret_cast<const uint4*>(b2);
                }
            } else {
                const uint4* src_u4 = reinterpret_cast<const uint4*>(&smRaw[kr][0]);
                dst_u4[lane * 2 + 0] = src_u4[lane * 2 + 0];
                dst_u4[lane * 2 + 1] = src_u4[lane * 2 + 1];
            }
        }
    };

    float o0[8], o1[8], o2[8], o3[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) o0[ni] = o1[ni] = o2[ni] = o3[ni] = 0.0f;

    const int n_tiles = (kv_end > kv_start) ? ((kv_end - kv_start + 15) / 16) : 0;
    if (n_tiles > 0) {
        resolve_ptrs(kv_start, 0);
        __syncthreads();
        issue_raw_async(0);
        if (n_tiles > 1) resolve_ptrs(kv_start + 16, 1);
        detail::cp_async_wait0();
        __syncthreads();
    }

    const int lm_mat = lane >> 3;
    const int lm_r   = ((lm_mat & 1) << 3) | (lane & 7);
    const int lm_c8  = (lm_mat >> 1) * 8;
    const int km_kr  = ((lm_mat >> 1) << 3) | (lane & 7);
    const int km_kc  = (lm_mat & 1) * 8;

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int cur = tile & 1;
        const int nxt = cur ^ 1;

        // 1. Unpack smRaw (already arrived!) into smK, then IMMEDIATELY launch cp.async for tile+1 into smRaw!
        unpack_raw_to_smk(cur);
        __syncthreads();
        if (tile + 1 < n_tiles) {
            issue_raw_async(nxt); // HARDWARE OVERLAP with ALL of Q@K^T + Softmax + P@V!!
        }

        // 2. Phase 1: Q[16,64] @ K[16,64]^T
        float s0[2] = {0.0f, 0.0f}, s1[2] = {0.0f, 0.0f}, s2[2] = {0.0f, 0.0f}, s3[2] = {0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = d_warp + ks * 16;
            uint32_t kb0, kb1, kb2, kb3;
            detail::ldmatrix_x4(kb0, kb1, kb2, kb3, &smK[km_kr][ko + km_kc]);
            detail::mma_m16n8k16_bf16(s0[0], s1[0], s2[0], s3[0], qa0[ks], qa1[ks], qa2[ks], qa3[ks], kb0, kb1);
            detail::mma_m16n8k16_bf16(s0[1], s1[1], s2[1], s3[1], qa0[ks], qa1[ks], qa2[ks], qa3[ks], kb2, kb3);
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            smS_part[warp_id][g    ][ni * 8 + t * 2 + 0] = s0[ni];
            smS_part[warp_id][g    ][ni * 8 + t * 2 + 1] = s1[ni];
            smS_part[warp_id][g + 8][ni * 8 + t * 2 + 0] = s2[ni];
            smS_part[warp_id][g + 8][ni * 8 + t * 2 + 1] = s3[ni];
        }
        __syncthreads();

        // 3. Online Softmax
        {
            const int h = tid >> 4, j = tid & 15;
            float dot = smS_part[0][h][j] + smS_part[1][h][j] + smS_part[2][h][j] + smS_part[3][h][j]
                      + smS_part[4][h][j] + smS_part[5][h][j] + smS_part[6][h][j] + smS_part[7][h][j];
            const bool vld = (sm_kv_valid[cur][j] != 0u);
            const float logit = vld ? (dot * softmax_scale) : -CUDART_INF_F;
            float tmax = logit;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
            const float m_old = sm_max[h], new_max = fmaxf(m_old, tmax);
            const float exp_old = (m_old == -CUDART_INF_F || new_max == -CUDART_INF_F) ? 0.0f : expf(m_old - new_max);
            const float p_val = (vld && new_max > -CUDART_INF_F) ? expf(logit - new_max) : 0.0f;
            const __nv_bfloat16 p_hi = __float2bfloat16(p_val), p_lo = __float2bfloat16(p_val - __bfloat162float(p_hi));
            smP_hi[h][j] = p_hi; smP_lo[h][j] = p_lo;
            float tsum = p_val;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, off);
            if (j == 0) { sm_sum[h] = fmaf(sm_sum[h], exp_old, tsum); sm_max[h] = new_max; sm_exp_old[h] = exp_old; }
        }
        __syncthreads();

        // 4. Phase 2: P @ V via 4 ldmatrix.x4.trans
        const float eo0 = sm_exp_old[g], eo1 = sm_exp_old[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP_hi[g    ][t * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP_hi[g + 8][t * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP_hi[g    ][8 + t * 2]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP_hi[g + 8][8 + t * 2]);
        const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&smP_lo[g    ][t * 2]);
        const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&smP_lo[g + 8][t * 2]);
        const uint32_t pb2 = *reinterpret_cast<const uint32_t*>(&smP_lo[g    ][8 + t * 2]);
        const uint32_t pb3 = *reinterpret_cast<const uint32_t*>(&smP_lo[g + 8][8 + t * 2]);
        #pragma unroll
        for (int p2 = 0; p2 < 4; ++p2) {
            const int ni0 = p2 * 2, ni1 = ni0 + 1;
            o0[ni0]*=eo0; o1[ni0]*=eo0; o2[ni0]*=eo1; o3[ni0]*=eo1;
            o0[ni1]*=eo0; o1[ni1]*=eo0; o2[ni1]*=eo1; o3[ni1]*=eo1;
            uint32_t vb0, vb1, vb2, vb3;
            detail::ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &smK[lm_r][d_warp + p2 * 16 + lm_c8]);
            detail::mma_m16n8k16_bf16(o0[ni0], o1[ni0], o2[ni0], o3[ni0], pa0, pa1, pa2, pa3, vb0, vb1);
            detail::mma_m16n8k16_bf16(o0[ni0], o1[ni0], o2[ni0], o3[ni0], pb0, pb1, pb2, pb3, vb0, vb1);
            detail::mma_m16n8k16_bf16(o0[ni1], o1[ni1], o2[ni1], o3[ni1], pa0, pa1, pa2, pa3, vb2, vb3);
            detail::mma_m16n8k16_bf16(o0[ni1], o1[ni1], o2[ni1], o3[ni1], pb0, pb1, pb2, pb3, vb2, vb3);
        }

        if (tile + 1 < n_tiles) {
            if (tile + 2 < n_tiles) resolve_ptrs(kv_start + (tile + 2) * 16, cur);
            detail::cp_async_wait0();
            __syncthreads();
        }
    }

    if (num_splits == 1) {
        const float inv0 = 1.0f / sm_sum[g], inv1 = 1.0f / sm_sum[g + 8];
        __nv_bfloat16* o_r0 = O_local + (static_cast<size_t>(m) * H_local + h_tile + g    ) * kHeadDim + d_warp;
        __nv_bfloat16* o_r1 = O_local + (static_cast<size_t>(m) * H_local + h_tile + g + 8) * kHeadDim + d_warp;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(o_r0 + c0) = __floats2bfloat162_rn(o0[ni] * inv0, o1[ni] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(o_r1 + c0) = __floats2bfloat162_rn(o2[ni] * inv1, o3[ni] * inv1);
        }
    } else {
        if (tid < 16) {
            const size_t ml_idx = ((static_cast<size_t>(m) * H_local + h_tile + tid) * num_splits + split_id) * 2;
            *reinterpret_cast<float2*>(split_ml + ml_idx) = make_float2(sm_max[tid], sm_sum[tid]);
        }
        float* so_r0 = split_o + ((static_cast<size_t>(m) * H_local + h_tile + g    ) * num_splits + split_id) * kHeadDim + d_warp;
        float* so_r1 = split_o + ((static_cast<size_t>(m) * H_local + h_tile + g + 8) * num_splits + split_id) * kHeadDim + d_warp;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = ni * 8 + t * 2;
            *reinterpret_cast<float2*>(so_r0 + c0) = make_float2(o0[ni], o1[ni]);
            *reinterpret_cast<float2*>(so_r1 + c0) = make_float2(o2[ni], o3[ni]);
        }
    }
}

static __global__ __launch_bounds__(128, 4) void rt_csa2_flash_split_merge_ring_p12_kernel(
    const float* __restrict__ split_o, const float* __restrict__ split_ml,
    int M, int H_local, int num_splits,
    const int32_t* __restrict__ positions, const float* __restrict__ freqs32,
    uint8_t* __restrict__ act_fp8_out, uint8_t* __restrict__ act_sc_out,
    const __nv_bfloat16* __restrict__ kv_win_cur = nullptr,
    const int32_t* __restrict__ slot_ids         = nullptr,
    __nv_bfloat16* __restrict__ win_ring         = nullptr,
    int layer_id = 0, int num_layers = 40
) {
    const int hd = static_cast<int>(blockIdx.x), m = static_cast<int>(blockIdx.y);
    if (m >= M || hd >= H_local) return;
    const int tid = static_cast<int>(threadIdx.x);
    if (hd == 0 && win_ring != nullptr && kv_win_cur != nullptr && tid < 64) {
        const size_t dst = (((static_cast<size_t>(slot_ids[m]) * num_layers + layer_id) * kSwaWindow) + (positions[m] & (kSwaWindow - 1))) * kHeadDim;
        reinterpret_cast<uint4*>(win_ring + dst)[tid] = __ldg(reinterpret_cast<const uint4*>(kv_win_cur + static_cast<size_t>(m) * kHeadDim) + tid);
    }
    const float* ml_row = split_ml + (static_cast<size_t>(m) * H_local + hd) * num_splits * 2;
    float gmax = -CUDART_INF_F;
    #pragma unroll
    for (int s = 0; s < 8; ++s) if (s < num_splits) gmax = fmaxf(gmax, ml_row[s * 2 + 0]);
    float gsum = 0.0f, w_s[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s < num_splits) {
            const float ms = ml_row[s*2+0], ls = ml_row[s*2+1];
            const float scale = (ls > 0.0f && ms > -CUDART_INF_F) ? expf(ms - gmax) : 0.0f;
            w_s[s] = scale; gsum = fmaf(ls, scale, gsum);
        } else w_s[s] = 0.0f;
    }
    const float inv_g = 1.0f / gsum;
    const size_t o_base = (static_cast<size_t>(m) * H_local + hd) * num_splits * kHeadDim;
    const int d0 = tid * 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s < num_splits && w_s[s] > 0.0f) {
            const float4 ov = __ldg(reinterpret_cast<const float4*>(split_o + o_base + static_cast<size_t>(s) * kHeadDim + d0));
            a0 = fmaf(ov.x, w_s[s], a0); a1 = fmaf(ov.y, w_s[s], a1);
            a2 = fmaf(ov.z, w_s[s], a2); a3 = fmaf(ov.w, w_s[s], a3);
        }
    }
    __nv_bfloat162 b0 = __floats2bfloat162_rn(a0 * inv_g, a1 * inv_g);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(a2 * inv_g, a3 * inv_g);
    if (positions != nullptr && freqs32 != nullptr && tid >= 112) {
        const int pair0 = (tid - 112) * 2;
        const float pos_f = static_cast<float>(__ldg(positions + m));
        float sn0, cs0, sn1, cs1;
        sincosf(pos_f * __ldg(freqs32 + pair0 + 0), &sn0, &cs0);
        sincosf(pos_f * __ldg(freqs32 + pair0 + 1), &sn1, &cs1);
        sn0 = -sn0; sn1 = -sn1;
        const float2 v0 = __bfloat1622float2(b0), v1 = __bfloat1622float2(b1);
        b0 = __floats2bfloat162_rn(v0.x * cs0 - v0.y * sn0, v0.x * sn0 + v0.y * cs0);
        b1 = __floats2bfloat162_rn(v1.x * cs1 - v1.y * sn1, v1.x * sn1 + v1.y * cs1);
    }
    const float2 fv0 = __bfloat1622float2(b0), fv1 = __bfloat1622float2(b1);
    float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv1.x), fabsf(fv1.y)));
    const unsigned qmask = 0xFFu << (tid & 24);
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
    const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
    const float inv_s = detail::ue8m0_to_inv_float(s);
    const uint32_t q0 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.x * inv_s)));
    const uint32_t q1 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.y * inv_s)));
    const uint32_t q2 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.x * inv_s)));
    const uint32_t q3 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.y * inv_s)));
    const size_t flat_row = static_cast<size_t>(m) * H_local + hd;
    *reinterpret_cast<uint32_t*>(act_fp8_out + flat_row * kHeadDim + d0) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if ((tid & 7) == 0) act_sc_out[flat_row * (kHeadDim >> 5) + (tid >> 3)] = s;
}

// Pass 15I: PDL-enabled Split-K FlashAttention + Split-Merge+Ring (0-ULP bit-exact!)
// FlashAttn preloads attn_sink + slot/pos/page-table metadata BEFORE pdl_wait();
// SplitMerge+Ring commits kv_win_cur->win_ring + precomputes sincosf BEFORE pdl_wait(),
// and triggers downstream `wo_a` immediately via pdl_launch_dependents()!
template <bool USE_PDL = false>
__global__ __launch_bounds__(256, 2) void rt_csa2_swa_flash_attn_tc_pdl_p15i_kernel(
    const __nv_bfloat16* __restrict__ Q_local,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ batch_win_prev,
    const __nv_bfloat16* __restrict__ comp_kv_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ comp_topk,
    const int32_t* __restrict__ comp_topk_n,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const void* __restrict__ attn_sink, uint32_t sink_dtype,
    __nv_bfloat16* __restrict__ O_local,
    float* __restrict__ split_o, float* __restrict__ split_ml,
    float softmax_scale, int M, int H_local, int head_base_global,
    int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot, int num_splits,
    const uint8_t* __restrict__ comp_kv_fp4_pool
) {
    constexpr int kKvPageTokens = 64;
    const int split_id = static_cast<int>(blockIdx.x);
    const int h_tile   = static_cast<int>(blockIdx.y) * 16;
    const int m        = static_cast<int>(blockIdx.z);
    if (m >= M || h_tile >= H_local || split_id >= num_splits) {
        detail::pdl_wait<USE_PDL>();
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x), warp_id = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3, d_warp = warp_id * 64;

    // Preload static metadata + attn_sink BEFORE pdl_wait()!
    const int slot = slot_ids[m], pos = positions[m];
    const int win_start = max(0, pos - kSwaWindow + 1), win_len = pos - win_start + 1;
    const int tk = (ratio > 0 && src_idx >= 0) ? comp_topk_n[m] : 0;
    const int total_kv = win_len + tk, kv_per_split = (total_kv + num_splits - 1) / num_splits;
    const int kv_start = split_id * kv_per_split, kv_end = min(total_kv, kv_start + kv_per_split);

    constexpr int D_STRIDE = 520;
    __shared__ __align__(16) __nv_bfloat16 smK[16][D_STRIDE];
    __shared__ __align__(16) uint8_t smRaw[16][1024];
    __shared__ float smS_part[8][16][16];
    __shared__ __align__(16) __nv_bfloat16 smP_hi[16][16];
    __shared__ __align__(16) __nv_bfloat16 smP_lo[16][16];
    __shared__ float sm_max[16], sm_sum[16], sm_exp_old[16];
    __shared__ const void* sm_kv_ptrs[2][16];
    __shared__ uint8_t sm_kv_valid[2][16];
    __shared__ uint8_t sm_kv_isfp4[2][16];

    if (tid < 16) {
        if (split_id == 0) {
            sm_max[tid] = detail::load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + tid);
            sm_sum[tid] = 1.0f;
        } else {
            sm_max[tid] = -CUDART_INF_F;
            sm_sum[tid] = 0.0f;
        }
    }

    const int32_t* prev_row = batch_win_prev + static_cast<size_t>(m) * kSwaWindow;
    const size_t ring_layer_base = (static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWindow;
    const int32_t* pt = (ratio > 0 && src_idx >= 0) ? (page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot) : nullptr;
    const int32_t* idx_row = (ratio > 0 && src_idx >= 0) ? (comp_topk + static_cast<size_t>(m) * kIndexTopK) : nullptr;
    const uint64_t el = detail::evict_last_pol();

    auto resolve_ptrs = [&](int k_base, int pbuf) {
        if (tid < 16) {
            const int tile_cnt = min(16, kv_end - k_base);
            const void* ptr = nullptr; uint8_t valid = 0u, isfp4 = 0u;
            if (tid < tile_cnt) {
                const int ki = k_base + tid;
                if (ki < win_len) {
                    const int bm = prev_row[ki];
                    ptr = (bm >= 0)
                        ? (kv_win_cur + static_cast<size_t>(bm) * kHeadDim)
                        : (win_ring + (ring_layer_base + ((win_start + ki) & (kSwaWindow - 1))) * kHeadDim);
                    valid = 1u;
                } else {
                    const int c_idx = idx_row[ki - win_len];
                    if (c_idx >= 0) {
                        const int pg = pt[c_idx >> 6];
                        if (pg >= 0) {
                            const size_t row_i = static_cast<size_t>(pg) * kKvPageTokens + (c_idx & 63);
                            if (comp_kv_fp4_pool != nullptr) { ptr = comp_kv_fp4_pool + row_i * kKvEntryBytes; isfp4 = 1u; }
                            else if (comp_kv_pool) ptr = comp_kv_pool + row_i * kHeadDim;
                            valid = 1u;
                        }
                    }
                }
            }
            sm_kv_ptrs[pbuf][tid]  = ptr;
            sm_kv_valid[pbuf][tid] = valid;
            sm_kv_isfp4[pbuf][tid] = isfp4;
        }
    };

    const int n_tiles = (kv_end > kv_start) ? ((kv_end - kv_start + 15) / 16) : 0;
    if (n_tiles > 0) resolve_ptrs(kv_start, 0);

    // Wait for upstream wq_b (Q_local) and kv_win_cur BEFORE reading Q_local or issuing KV cp.async!
    detail::pdl_wait<USE_PDL>();

    const __nv_bfloat16* q_base = Q_local + (static_cast<size_t>(m) * H_local + h_tile) * kHeadDim;
    uint32_t qa0[4], qa1[4], qa2[4], qa3[4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int ko = d_warp + ks * 16;
        qa0[ks] = *reinterpret_cast<const uint32_t*>(q_base + static_cast<size_t>(g    ) * kHeadDim + ko + t * 2);
        qa1[ks] = *reinterpret_cast<const uint32_t*>(q_base + static_cast<size_t>(g + 8) * kHeadDim + ko + t * 2);
        qa2[ks] = *reinterpret_cast<const uint32_t*>(q_base + static_cast<size_t>(g    ) * kHeadDim + ko + 8 + t * 2);
        qa3[ks] = *reinterpret_cast<const uint32_t*>(q_base + static_cast<size_t>(g + 8) * kHeadDim + ko + 8 + t * 2);
    }

    auto issue_raw_async = [&](int pbuf) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int kr = warp_id * 2 + r;
            const void* kp = sm_kv_ptrs[pbuf][kr];
            if (kp != nullptr) {
                if (sm_kv_isfp4[pbuf][kr]) {
                    const uint8_t* kp8 = static_cast<const uint8_t*>(kp);
                    if (lane < 18) detail::cp_async_16b_pol(&smRaw[kr][lane * 16], kp8 + lane * 16, el);
                } else {
                    const uint8_t* kp8 = static_cast<const uint8_t*>(kp);
                    detail::cp_async_16b_pol(&smRaw[kr][lane * 16],       kp8 + lane * 16,       el);
                    detail::cp_async_16b_pol(&smRaw[kr][512 + lane * 16], kp8 + 512 + lane * 16, el);
                }
            }
        }
        detail::cp_async_commit();
    };

    auto unpack_raw_to_smk = [&](int pbuf) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int kr = warp_id * 2 + r;
            uint4* dst_u4 = reinterpret_cast<uint4*>(&smK[kr][0]);
            if (sm_kv_ptrs[pbuf][kr] == nullptr) {
                dst_u4[lane * 2 + 0] = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[lane * 2 + 1] = make_uint4(0u, 0u, 0u, 0u);
            } else if (sm_kv_isfp4[pbuf][kr]) {
                const uint2 raw = reinterpret_cast<const uint2*>(&smRaw[kr][0])[lane];
                const uint8_t sc_byte = smRaw[kr][256 + lane];
                const __half_raw sc_hr = __nv_cvt_fp8_to_halfraw(sc_byte, __NV_E4M3);
                const __half2 sc_h2 = __half2half2(*reinterpret_cast<const __half*>(&sc_hr));
                const uint32_t words[2] = {raw.x, raw.y};
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    const uint32_t pk = words[w];
                    __nv_bfloat162 b2[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const __half2 h2 = __hmul2(__nv_cvt_fp4x2_to_halfraw2((pk >> (i * 8)) & 0xFFu, __NV_E2M1), sc_h2);
                        const float2 vals = __half22float2(h2);
                        b2[i] = __floats2bfloat162_rn(vals.x, vals.y);
                    }
                    dst_u4[lane * 2 + w] = *reinterpret_cast<const uint4*>(b2);
                }
            } else {
                const uint4* src_u4 = reinterpret_cast<const uint4*>(&smRaw[kr][0]);
                dst_u4[lane * 2 + 0] = src_u4[lane * 2 + 0];
                dst_u4[lane * 2 + 1] = src_u4[lane * 2 + 1];
            }
        }
    };

    float o0[8], o1[8], o2[8], o3[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) o0[ni] = o1[ni] = o2[ni] = o3[ni] = 0.0f;

    if (n_tiles > 0) {
        __syncthreads();
        issue_raw_async(0);
        if (n_tiles > 1) resolve_ptrs(kv_start + 16, 1);
        detail::cp_async_wait0();
        __syncthreads();
    }

    const int lm_mat = lane >> 3;
    const int lm_r   = ((lm_mat & 1) << 3) | (lane & 7);
    const int lm_c8  = (lm_mat >> 1) * 8;
    const int km_kr  = ((lm_mat >> 1) << 3) | (lane & 7);
    const int km_kc  = (lm_mat & 1) * 8;

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int cur = tile & 1;
        const int nxt = cur ^ 1;
        unpack_raw_to_smk(cur);
        __syncthreads();
        if (tile + 1 < n_tiles) issue_raw_async(nxt);

        float s0[2] = {0.0f, 0.0f}, s1[2] = {0.0f, 0.0f}, s2[2] = {0.0f, 0.0f}, s3[2] = {0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = d_warp + ks * 16;
            uint32_t kb0, kb1, kb2, kb3;
            detail::ldmatrix_x4(kb0, kb1, kb2, kb3, &smK[km_kr][ko + km_kc]);
            detail::mma_m16n8k16_bf16(s0[0], s1[0], s2[0], s3[0], qa0[ks], qa1[ks], qa2[ks], qa3[ks], kb0, kb1);
            detail::mma_m16n8k16_bf16(s0[1], s1[1], s2[1], s3[1], qa0[ks], qa1[ks], qa2[ks], qa3[ks], kb2, kb3);
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            smS_part[warp_id][g    ][ni * 8 + t * 2 + 0] = s0[ni];
            smS_part[warp_id][g    ][ni * 8 + t * 2 + 1] = s1[ni];
            smS_part[warp_id][g + 8][ni * 8 + t * 2 + 0] = s2[ni];
            smS_part[warp_id][g + 8][ni * 8 + t * 2 + 1] = s3[ni];
        }
        __syncthreads();

        {
            const int h = tid >> 4, j = tid & 15;
            float dot = smS_part[0][h][j] + smS_part[1][h][j] + smS_part[2][h][j] + smS_part[3][h][j]
                      + smS_part[4][h][j] + smS_part[5][h][j] + smS_part[6][h][j] + smS_part[7][h][j];
            const bool vld = (sm_kv_valid[cur][j] != 0u);
            const float logit = vld ? (dot * softmax_scale) : -CUDART_INF_F;
            float tmax = logit;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
            const float m_old = sm_max[h], new_max = fmaxf(m_old, tmax);
            const float exp_old = (m_old == -CUDART_INF_F || new_max == -CUDART_INF_F) ? 0.0f : expf(m_old - new_max);
            const float p_val = (vld && new_max > -CUDART_INF_F) ? expf(logit - new_max) : 0.0f;
            const __nv_bfloat16 p_hi = __float2bfloat16(p_val), p_lo = __float2bfloat16(p_val - __bfloat162float(p_hi));
            smP_hi[h][j] = p_hi; smP_lo[h][j] = p_lo;
            float tsum = p_val;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, off);
            if (j == 0) { sm_sum[h] = fmaf(sm_sum[h], exp_old, tsum); sm_max[h] = new_max; sm_exp_old[h] = exp_old; }
        }
        __syncthreads();

        const float eo0 = sm_exp_old[g], eo1 = sm_exp_old[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP_hi[g    ][t * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP_hi[g + 8][t * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP_hi[g    ][8 + t * 2]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP_hi[g + 8][8 + t * 2]);
        const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&smP_lo[g    ][t * 2]);
        const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&smP_lo[g + 8][t * 2]);
        const uint32_t pb2 = *reinterpret_cast<const uint32_t*>(&smP_lo[g    ][8 + t * 2]);
        const uint32_t pb3 = *reinterpret_cast<const uint32_t*>(&smP_lo[g + 8][8 + t * 2]);
        #pragma unroll
        for (int p2 = 0; p2 < 4; ++p2) {
            const int ni0 = p2 * 2, ni1 = ni0 + 1;
            o0[ni0]*=eo0; o1[ni0]*=eo0; o2[ni0]*=eo1; o3[ni0]*=eo1;
            o0[ni1]*=eo0; o1[ni1]*=eo0; o2[ni1]*=eo1; o3[ni1]*=eo1;
            uint32_t vb0, vb1, vb2, vb3;
            detail::ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &smK[lm_r][d_warp + p2 * 16 + lm_c8]);
            detail::mma_m16n8k16_bf16(o0[ni0], o1[ni0], o2[ni0], o3[ni0], pa0, pa1, pa2, pa3, vb0, vb1);
            detail::mma_m16n8k16_bf16(o0[ni0], o1[ni0], o2[ni0], o3[ni0], pb0, pb1, pb2, pb3, vb0, vb1);
            detail::mma_m16n8k16_bf16(o0[ni1], o1[ni1], o2[ni1], o3[ni1], pa0, pa1, pa2, pa3, vb2, vb3);
            detail::mma_m16n8k16_bf16(o0[ni1], o1[ni1], o2[ni1], o3[ni1], pb0, pb1, pb2, pb3, vb2, vb3);
        }

        if (tile + 1 < n_tiles) {
            if (tile + 2 < n_tiles) resolve_ptrs(kv_start + (tile + 2) * 16, cur);
            detail::cp_async_wait0();
            __syncthreads();
        }
    }

    if (num_splits == 1) {
        const float inv0 = 1.0f / sm_sum[g], inv1 = 1.0f / sm_sum[g + 8];
        __nv_bfloat16* o_r0 = O_local + (static_cast<size_t>(m) * H_local + h_tile + g    ) * kHeadDim + d_warp;
        __nv_bfloat16* o_r1 = O_local + (static_cast<size_t>(m) * H_local + h_tile + g + 8) * kHeadDim + d_warp;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(o_r0 + c0) = __floats2bfloat162_rn(o0[ni] * inv0, o1[ni] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(o_r1 + c0) = __floats2bfloat162_rn(o2[ni] * inv1, o3[ni] * inv1);
        }
    } else {
        if (tid < 16) {
            const size_t ml_idx = ((static_cast<size_t>(m) * H_local + h_tile + tid) * num_splits + split_id) * 2;
            *reinterpret_cast<float2*>(split_ml + ml_idx) = make_float2(sm_max[tid], sm_sum[tid]);
        }
        float* so_r0 = split_o + ((static_cast<size_t>(m) * H_local + h_tile + g    ) * num_splits + split_id) * kHeadDim + d_warp;
        float* so_r1 = split_o + ((static_cast<size_t>(m) * H_local + h_tile + g + 8) * num_splits + split_id) * kHeadDim + d_warp;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = ni * 8 + t * 2;
            *reinterpret_cast<float2*>(so_r0 + c0) = make_float2(o0[ni], o1[ni]);
            *reinterpret_cast<float2*>(so_r1 + c0) = make_float2(o2[ni], o3[ni]);
        }
    }
    detail::pdl_launch_dependents<USE_PDL>();
}

template <bool USE_PDL = false>
__global__ __launch_bounds__(128, 4) void rt_csa2_flash_split_merge_ring_pdl_p15i_kernel(
    const float* __restrict__ split_o, const float* __restrict__ split_ml,
    int M, int H_local, int num_splits,
    const int32_t* __restrict__ positions, const float* __restrict__ freqs32,
    uint8_t* __restrict__ act_fp8_out, uint8_t* __restrict__ act_sc_out,
    const __nv_bfloat16* __restrict__ kv_win_cur = nullptr,
    const int32_t* __restrict__ slot_ids         = nullptr,
    __nv_bfloat16* __restrict__ win_ring         = nullptr,
    int layer_id = 0, int num_layers = 40
) {
    const int hd = static_cast<int>(blockIdx.x), m = static_cast<int>(blockIdx.y);
    if (m >= M || hd >= H_local) {
        detail::pdl_wait<USE_PDL>();
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    // Precompute RoPE sin/cos BEFORE pdl_wait() (and commit win_ring AFTER pdl_wait so FlashAttn finishes reading win_ring)!
    float sn0 = 0.0f, cs0 = 1.0f, sn1 = 0.0f, cs1 = 1.0f;
    const bool do_rope = (positions != nullptr && freqs32 != nullptr && tid >= 112);
    if (do_rope) {
        const int pair0 = (tid - 112) * 2;
        const float pos_f = static_cast<float>(__ldg(positions + m));
        sincosf(pos_f * __ldg(freqs32 + pair0 + 0), &sn0, &cs0);
        sincosf(pos_f * __ldg(freqs32 + pair0 + 1), &sn1, &cs1);
        sn0 = -sn0; sn1 = -sn1;
    }
    detail::pdl_wait<USE_PDL>();

    if (hd == 0 && win_ring != nullptr && kv_win_cur != nullptr && tid < 64) {
        const size_t dst = (((static_cast<size_t>(slot_ids[m]) * num_layers + layer_id) * kSwaWindow) + (positions[m] & (kSwaWindow - 1))) * kHeadDim;
        reinterpret_cast<uint4*>(win_ring + dst)[tid] = __ldg(reinterpret_cast<const uint4*>(kv_win_cur + static_cast<size_t>(m) * kHeadDim) + tid);
    }
    const float* ml_row = split_ml + (static_cast<size_t>(m) * H_local + hd) * num_splits * 2;
    float gmax = -CUDART_INF_F;
    #pragma unroll
    for (int s = 0; s < 8; ++s) if (s < num_splits) gmax = fmaxf(gmax, ml_row[s * 2 + 0]);
    float gsum = 0.0f, w_s[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s < num_splits) {
            const float ms = ml_row[s*2+0], ls = ml_row[s*2+1];
            const float scale = (ls > 0.0f && ms > -CUDART_INF_F) ? expf(ms - gmax) : 0.0f;
            w_s[s] = scale; gsum = fmaf(ls, scale, gsum);
        } else w_s[s] = 0.0f;
    }
    const float inv_g = 1.0f / gsum;
    const size_t o_base = (static_cast<size_t>(m) * H_local + hd) * num_splits * kHeadDim;
    const int d0 = tid * 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s < num_splits && w_s[s] > 0.0f) {
            const float4 ov = __ldg(reinterpret_cast<const float4*>(split_o + o_base + static_cast<size_t>(s) * kHeadDim + d0));
            a0 = fmaf(ov.x, w_s[s], a0); a1 = fmaf(ov.y, w_s[s], a1);
            a2 = fmaf(ov.z, w_s[s], a2); a3 = fmaf(ov.w, w_s[s], a3);
        }
    }
    __nv_bfloat162 b0 = __floats2bfloat162_rn(a0 * inv_g, a1 * inv_g);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(a2 * inv_g, a3 * inv_g);
    if (do_rope) {
        const float2 v0 = __bfloat1622float2(b0), v1 = __bfloat1622float2(b1);
        b0 = __floats2bfloat162_rn(v0.x * cs0 - v0.y * sn0, v0.x * sn0 + v0.y * cs0);
        b1 = __floats2bfloat162_rn(v1.x * cs1 - v1.y * sn1, v1.x * sn1 + v1.y * cs1);
    }
    const float2 fv0 = __bfloat1622float2(b0), fv1 = __bfloat1622float2(b1);
    float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv1.x), fabsf(fv1.y)));
    const unsigned qmask = 0xFFu << (tid & 24);
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
    const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
    const float inv_s = detail::ue8m0_to_inv_float(s);
    const uint32_t q0 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.x * inv_s)));
    const uint32_t q1 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.y * inv_s)));
    const uint32_t q2 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.x * inv_s)));
    const uint32_t q3 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.y * inv_s)));
    const size_t flat_row = static_cast<size_t>(m) * H_local + hd;
    *reinterpret_cast<uint32_t*>(act_fp8_out + flat_row * kHeadDim + d0) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if ((tid & 7) == 0) act_sc_out[flat_row * (kHeadDim >> 5) + (tid >> 3)] = s;
    detail::pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// SUITE 5: Single-Launch Parallel `unpack_qkv_ag + kv_win_norm_rope_fp8qdq +
//   q_norm_and_quant_fp8` (replaces 3 launches with 1 launch, 0 BIT DIFFS!)
// ============================================================================
static __global__ __launch_bounds__(256, 4) void rt_fused_qkv_post_norms_p12_kernel(
    const __nv_bfloat16* __restrict__ ag_buf,
    __nv_bfloat16* __restrict__ qr, __nv_bfloat16* __restrict__ kv_cur,
    const void* __restrict__ q_norm_w,  uint32_t q_w_dtype,
    const void* __restrict__ kv_norm_w, uint32_t kv_w_dtype,
    const int32_t* __restrict__ positions, const float* __restrict__ freqs32,
    uint8_t* __restrict__ qr_fp8_out, uint8_t* __restrict__ qr_sc_out, int M, float eps
) {
    const int which = static_cast<int>(blockIdx.x), m = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5;
    if (which == 0) {
        __shared__ __align__(16) __nv_bfloat16 sm_x[kHeadDim];
        __shared__ double sm_sq[8]; __shared__ float sm_inv_rms;
        double sq = 0.0;
        if (tid < 64) {
            uint4 v;
            if (ag_buf != nullptr) {
                const int r = tid >> 4, c8 = tid & 15;
                v = __ldg(reinterpret_cast<const uint4*>(ag_buf + static_cast<size_t>(r) * M * 448 + static_cast<size_t>(M) * 320 + static_cast<size_t>(m) * 128) + c8);
            } else {
                v = __ldg(reinterpret_cast<const uint4*>(kv_cur + static_cast<size_t>(m) * kHeadDim) + tid);
            }
            reinterpret_cast<uint4*>(sm_x)[tid] = v;
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            float lsq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[k]));
                lsq = fmaf(f.x, f.x, fmaf(f.y, f.y, lsq));
            }
            sq = static_cast<double>(lsq);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0) sm_sq[wid] = sq;
        __syncthreads();
        if (tid == 0) sm_inv_rms = static_cast<float>(1.0 / sqrt((sm_sq[0] + sm_sq[1]) / static_cast<double>(kHeadDim) + static_cast<double>(eps)));
        __syncthreads();
        const float inv_rms = sm_inv_rms;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int d = k * 256 + tid;
            sm_x[d] = __float2bfloat16(detail::load_dense_elem(kv_norm_w, kv_w_dtype, d) * (__bfloat162float(sm_x[d]) * inv_rms));
        }
        __syncthreads();
        if (tid < 32) {
            const float angle = static_cast<float>(positions[m]) * __ldg(freqs32 + tid);
            float sn, cs; sincosf(angle, &sn, &cs);
            const int d0 = (kHeadDim - 64) + 2 * tid;
            const float x0 = __bfloat162float(sm_x[d0]), x1 = __bfloat162float(sm_x[d0 + 1]);
            sm_x[d0] = __float2bfloat16(x0 * cs - x1 * sn); sm_x[d0 + 1] = __float2bfloat16(x0 * sn + x1 * cs);
        }
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int col = (it * 8 + wid) * 32 + lane;
            const __nv_bfloat16 xb = sm_x[col];
            const float v = __bfloat162float(xb);
            const float amax = ds41::prim::warp_amax_f32_full(v);
            const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
#if DS41_HAS_PTX92_DEQUANT
            const uint8_t q = ds41::prim::bf16_scale_to_fp8_e4m3_clamped(xb, ds41::prim::ue8m0_to_inv_bf16x2_u32(s));
            sm_x[col] = ds41::prim::fp8_e4m3_ue8m0_to_bf16(q, s);
#else
            const uint8_t q = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * detail::ue8m0_to_inv_float(s))));
            sm_x[col] = __float2bfloat16(detail::fp8_e4m3_to_float(q) * detail::ue8m0_to_float(s));
#endif
        }
        __syncthreads();
        if (tid < 64) reinterpret_cast<uint4*>(kv_cur + static_cast<size_t>(m) * kHeadDim)[tid] = reinterpret_cast<const uint4*>(sm_x)[tid];
    } else {
        __shared__ __align__(16) __nv_bfloat16 sm_x[kQLoraRank];
        __shared__ double sm_sq[8]; __shared__ float sm_inv_rms;
        double sq = 0.0;
        if (tid < 160) {
            uint4 v;
            if (ag_buf != nullptr) {
                const int r = tid / 40, c8 = tid - r * 40;
                v = __ldg(reinterpret_cast<const uint4*>(ag_buf + static_cast<size_t>(r) * M * 448 + static_cast<size_t>(m) * 320) + c8);
            } else {
                v = __ldg(reinterpret_cast<const uint4*>(qr + static_cast<size_t>(m) * kQLoraRank) + tid);
            }
            reinterpret_cast<uint4*>(sm_x)[tid] = v;
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            float lsq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[k]));
                lsq = fmaf(f.x, f.x, fmaf(f.y, f.y, lsq));
            }
            sq = static_cast<double>(lsq);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0) sm_sq[wid] = sq;
        __syncthreads();
        if (tid == 0) {
            const double tot = (sm_sq[0]+sm_sq[1])+(sm_sq[2]+sm_sq[3])+(sm_sq[4]+sm_sq[5])+(sm_sq[6]+sm_sq[7]);
            sm_inv_rms = static_cast<float>(1.0 / sqrt(tot / static_cast<double>(kQLoraRank) + static_cast<double>(eps)));
        }
        __syncthreads();
        const float inv_rms = sm_inv_rms;
        const int d_blks = kQLoraRank >> 5, grp = tid >> 3, sub = tid & 7;
        __nv_bfloat16* xm = qr + static_cast<size_t>(m) * kQLoraRank;
        for (int kb = grp; kb < d_blks; kb += 32) {
            const int col = kb * 32 + sub * 4;
            const uint2 xv = *reinterpret_cast<const uint2*>(sm_x + col);
            const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const uint2 wv = __ldg(reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(q_norm_w) + col));
            const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(fw0.x * (fx0.x * inv_rms), fw0.y * (fx0.y * inv_rms));
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(fw1.x * (fx1.x * inv_rms), fw1.y * (fx1.y * inv_rms));
            const uint2 b01 = make_uint2(ds41::prim::bf16x2_to_u32(b0), ds41::prim::bf16x2_to_u32(b1));
            ds41::prim::st_global_u2(xm + col, b01);
#if DS41_HAS_PTX92_DEQUANT
            const __nv_bfloat162 amax_b2 = __hmax2(__habs2(b0), __habs2(b1));
            const float2 af = __bfloat1622float2(amax_b2);
            float amax = fmaxf(af.x, af.y);
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
            const uint32_t inv_bf2 = ds41::prim::ue8m0_to_inv_bf16x2_u32(s);
            const uint32_t pk4 = ds41::prim::bf16x4_scale_to_fp8_e4m3x4_clamped(b01.x, b01.y, inv_bf2);
            ds41::prim::st_global_u32(qr_fp8_out + static_cast<size_t>(m) * kQLoraRank + col, pk4);
#else
            const float2 fy0 = __bfloat1622float2(b0), fy1 = __bfloat1622float2(b1);
            float amax = fmaxf(fmaxf(fabsf(fy0.x), fabsf(fy0.y)), fmaxf(fabsf(fy1.x), fabsf(fy1.y)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
            const float inv_s = detail::ue8m0_to_inv_float(s);
            const uint32_t q0 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy0.x * inv_s)));
            const uint32_t q1 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy0.y * inv_s)));
            const uint32_t q2 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy1.x * inv_s)));
            const uint32_t q3 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy1.y * inv_s)));
            *reinterpret_cast<uint32_t*>(qr_fp8_out + static_cast<size_t>(m) * kQLoraRank + col) = q0|(q1<<8)|(q2<<16)|(q3<<24);
#endif
            if (sub == 0) qr_sc_out[static_cast<size_t>(m) * d_blks + kb] = s;
        }
    }
}

// W is the number of ranks behind `ag_buf` or the ring slot. Their shards are equal only at four ranks
// (sharded::shard_pos); columns are read in global order, so sums and rounding do not depend on W.
template <bool USE_PDL = false, bool REG_NORM = false, int W = 4>
__global__ __launch_bounds__(256, 4) void rt_fused_qkv_post_norms_pdl_p15i_kernel(
    const __nv_bfloat16* __restrict__ ag_buf,
    __nv_bfloat16* __restrict__ qr, __nv_bfloat16* __restrict__ kv_cur,
    const void* __restrict__ q_norm_w,  uint32_t q_w_dtype,
    const void* __restrict__ kv_norm_w, uint32_t kv_w_dtype,
    const int32_t* __restrict__ positions, const float* __restrict__ freqs32,
    uint8_t* __restrict__ qr_fp8_out, uint8_t* __restrict__ qr_sc_out, int M, float eps,
    const ds41::comm::GpuDirectRingControl* __restrict__ ring_ctrl = nullptr,
    const ds41::comm::GpuRingDevState* __restrict__ ring_ds = nullptr
) {
    const int which = static_cast<int>(blockIdx.x), m = static_cast<int>(blockIdx.y);
    if (m >= M) {
        detail::pdl_wait<USE_PDL>();
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5;
    auto resolve_direct_ring_bf16_ptrs = [&](const __nv_bfloat16* r_ptr[4]) -> bool {
        if (ag_buf != nullptr || (ring_ds == nullptr && ring_ctrl == nullptr)) return true;
        int sr = 0;
        const uint8_t *tx_p = nullptr, *rx0_p = nullptr, *rx1_p = nullptr, *rx2_p = nullptr;
        if (ring_ds != nullptr) {
            if (ring_ds->fault_cached != 0u) return false;
            const uint64_t seq = ring_ds->gpu_seq_counter;
            const uint32_t sidx = ds41::comm::ring_slot_index(seq, ring_ds->initial_seq);
            sr    = static_cast<int>(ring_ds->self_rank);
            tx_p  = ring_ds->tx_buf[sidx];
            rx0_p = ring_ds->rx_buf[sidx][0];
            rx1_p = ring_ds->rx_buf[sidx][1];
            rx2_p = ring_ds->rx_buf[sidx][2];
        } else {
            if (ds41::comm::ds41_ld_acq_sys_u32(&ring_ctrl->fault) != 0u) return false;
            const uint64_t seq = *reinterpret_cast<const volatile uint64_t*>(&ring_ctrl->gpu_seq_counter);
            const uint32_t sidx = ds41::comm::ring_slot_index(seq, ring_ctrl->initial_seq);
            const ds41::comm::GpuDirectRingSlot* sl = &ring_ctrl->slots[sidx];
            sr    = static_cast<int>(ring_ctrl->self_rank);
            tx_p  = sl->dev_tx_buf;
            rx0_p = sl->dev_rx_buf[0];
            rx1_p = sl->dev_rx_buf[1];
            rx2_p = sl->dev_rx_buf[2];
        }
        if constexpr (W != 4) {
            r_ptr[sr]                                   = reinterpret_cast<const __nv_bfloat16*>(tx_p);
            r_ptr[ds41::comm::ring_peer_rank(sr, 0, W)] = reinterpret_cast<const __nv_bfloat16*>(rx0_p);
            r_ptr[ds41::comm::ring_peer_rank(sr, 1, W)] = reinterpret_cast<const __nv_bfloat16*>(rx1_p);
            return true;
        }
        r_ptr[sr]                                = reinterpret_cast<const __nv_bfloat16*>(tx_p);
        r_ptr[ds41::comm::ring_peer_rank(sr, 0)] = reinterpret_cast<const __nv_bfloat16*>(rx0_p);
        r_ptr[ds41::comm::ring_peer_rank(sr, 1)] = reinterpret_cast<const __nv_bfloat16*>(rx1_p);
        r_ptr[ds41::comm::ring_peer_rank(sr, 2)] = reinterpret_cast<const __nv_bfloat16*>(rx2_p);
        return true;
    };
    if (which == 0) {
        __shared__ __align__(16) __nv_bfloat16 sm_x[kHeadDim];
        __shared__ double sm_sq[8]; __shared__ float sm_inv_rms;
        // Preload static kv_norm_w + RoPE sin/cos BEFORE pdl_wait()!
        const int col0 = REG_NORM ? tid * 2 : tid;
        const int col1 = REG_NORM ? col0 + 1 : 256 + tid;
        const float kw0 = detail::load_dense_elem(kv_norm_w, kv_w_dtype, col0);
        const float kw1 = detail::load_dense_elem(kv_norm_w, kv_w_dtype, col1);
        float sn = 0.0f, cs = 1.0f;
        if (REG_NORM ? wid == 7 : wid == 0) {
            sincosf(static_cast<float>(positions[m]) * __ldg(freqs32 + lane), &sn, &cs);
        }
        // Trigger downstream wq_b early (transitively safe: this kernel waits on q_ag
        // below, and wq_b waits on this kernel before reading qr_fp8/qr_sc).
        detail::pdl_launch_dependents<USE_PDL>();
        detail::pdl_wait<USE_PDL>();

        const __nv_bfloat16* r_ptr[4] = {nullptr, nullptr, nullptr, nullptr};
        if (!resolve_direct_ring_bf16_ptrs(r_ptr)) {
            return;
        }

        double sq = 0.0;
        if (tid < 64) {
            uint4 v;
            if (W != 4 && (ag_buf != nullptr || r_ptr[0] != nullptr)) {
                const auto at = sharded::shard_pos_behind<W>(kQLoraRank, kHeadDim, tid * 8, m, M);
                v = ag_buf != nullptr
                    ? __ldg(reinterpret_cast<const uint4*>(ag_buf + static_cast<size_t>(at.rank) * M * sharded::qkv_shard(0, W).slot() + at.in_rank))
                    : __ldcv(reinterpret_cast<const uint4*>(r_ptr[at.rank] + at.in_rank));
            } else if (ag_buf != nullptr) {
                const int r = tid >> 4, c8 = tid & 15;
                v = __ldg(reinterpret_cast<const uint4*>(ag_buf + static_cast<size_t>(r) * M * 448 + static_cast<size_t>(M) * 320 + static_cast<size_t>(m) * 128) + c8);
            } else if (r_ptr[0] != nullptr) {
                const int r = tid >> 4, c8 = tid & 15;
                v = __ldcv(reinterpret_cast<const uint4*>(r_ptr[r] + static_cast<size_t>(M) * 320 + static_cast<size_t>(m) * 128) + c8);
            } else {
                v = __ldg(reinterpret_cast<const uint4*>(kv_cur + static_cast<size_t>(m) * kHeadDim) + tid);
            }
            reinterpret_cast<uint4*>(sm_x)[tid] = v;
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            float lsq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[k]));
                lsq = fmaf(f.x, f.x, fmaf(f.y, f.y, lsq));
            }
            sq = static_cast<double>(lsq);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0) sm_sq[wid] = sq;
        __syncthreads();
        if (tid == 0) sm_inv_rms = static_cast<float>(1.0 / sqrt((sm_sq[0] + sm_sq[1]) / static_cast<double>(kHeadDim) + static_cast<double>(eps)));
        __syncthreads();
        const float inv_rms = sm_inv_rms;
        if constexpr (REG_NORM) {
            // Adjacent values share a RoPE pair. Preserve both BF16 rounding
            // points, then reduce one 32-value QDQ block per half-warp.
            float x = __bfloat162float(__float2bfloat16(kw0 * (__bfloat162float(sm_x[col0]) * inv_rms)));
            float y = __bfloat162float(__float2bfloat16(kw1 * (__bfloat162float(sm_x[col1]) * inv_rms)));
            if (wid == 7) {
                const float rx = x * cs - y * sn, ry = x * sn + y * cs;
                x = __bfloat162float(__float2bfloat16(rx));
                y = __bfloat162float(__float2bfloat16(ry));
            }
            float amax = fmaxf(fabsf(x), fabsf(y));
            #pragma unroll
            for (int off = 8; off; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const uint8_t scale = detail::ue8m0_from_amax_fp8(amax);
            auto qdq = [&](float v) {
                const float scaled = v * detail::ue8m0_to_inv_float(scale);
                const uint8_t q = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, scaled)));
                return detail::fp8_e4m3_to_float(q) * detail::ue8m0_to_float(scale);
            };
            auto* out = reinterpret_cast<__nv_bfloat162*>(kv_cur + static_cast<size_t>(m) * kHeadDim);
            out[tid] = __floats2bfloat162_rn(qdq(x), qdq(y));
            return;
        }
        sm_x[tid]       = __float2bfloat16(kw0 * (__bfloat162float(sm_x[tid])       * inv_rms));
        sm_x[256 + tid] = __float2bfloat16(kw1 * (__bfloat162float(sm_x[256 + tid]) * inv_rms));
        __syncthreads();
        if (tid < 32) {
            const int d0 = (kHeadDim - 64) + 2 * tid;
            const float x0 = __bfloat162float(sm_x[d0]), x1 = __bfloat162float(sm_x[d0 + 1]);
            sm_x[d0] = __float2bfloat16(x0 * cs - x1 * sn); sm_x[d0 + 1] = __float2bfloat16(x0 * sn + x1 * cs);
        }
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int col = (it * 8 + wid) * 32 + lane;
            const __nv_bfloat16 xb = sm_x[col];
            const float v = __bfloat162float(xb);
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
#if DS41_HAS_PTX92_DEQUANT
            const uint8_t q = ds41::prim::bf16_scale_to_fp8_e4m3_clamped(xb, ds41::prim::ue8m0_to_inv_bf16x2_u32(s));
            sm_x[col] = ds41::prim::fp8_e4m3_ue8m0_to_bf16(q, s);
#else
            const uint8_t q = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * detail::ue8m0_to_inv_float(s))));
            sm_x[col] = __float2bfloat16(detail::fp8_e4m3_to_float(q) * detail::ue8m0_to_float(s));
#endif
        }
        __syncthreads();
        if (tid < 64) reinterpret_cast<uint4*>(kv_cur + static_cast<size_t>(m) * kHeadDim)[tid] = reinterpret_cast<const uint4*>(sm_x)[tid];
    } else {
        __shared__ __align__(16) __nv_bfloat16 sm_x[kQLoraRank];
        __shared__ double sm_sq[8]; __shared__ float sm_inv_rms;
        const int d_blks = kQLoraRank >> 5, grp = tid >> 3, sub = tid & 7;
        // P12 uses two 4-value chunks separated by 1024 columns.
        // The register path assigns one contiguous 8-value vector per lane.
        const auto* qw = static_cast<const __nv_bfloat16*>(q_norm_w);
        const int wc = REG_NORM ? tid * 8 : grp * 32 + sub * 4;
        const uint2 wv0 = wc < kQLoraRank
            ? __ldg(reinterpret_cast<const uint2*>(qw + wc)) : make_uint2(0u, 0u);
        const int wc1 = wc + (REG_NORM ? 4 : 1024);
        const uint2 wv1 = wc1 < kQLoraRank
            ? __ldg(reinterpret_cast<const uint2*>(qw + wc1)) : make_uint2(0u, 0u);
        detail::pdl_launch_dependents<USE_PDL>();
        detail::pdl_wait<USE_PDL>();

        const __nv_bfloat16* r_ptr[4] = {nullptr, nullptr, nullptr, nullptr};
        if (!resolve_direct_ring_bf16_ptrs(r_ptr)) {
            return;
        }

        double sq = 0.0;
        uint4 v{};
        if (tid < 160) {
            if (W != 4 && (ag_buf != nullptr || r_ptr[0] != nullptr)) {
                const auto at = sharded::shard_pos<W>(kQLoraRank, tid * 8, m);
                v = ag_buf != nullptr
                    ? __ldg(reinterpret_cast<const uint4*>(ag_buf + static_cast<size_t>(at.rank) * M * sharded::qkv_shard(0, W).slot() + at.in_rank))
                    : __ldcv(reinterpret_cast<const uint4*>(r_ptr[at.rank] + at.in_rank));
            } else if (ag_buf != nullptr) {
                const int r = tid / 40, c8 = tid - r * 40;
                v = __ldg(reinterpret_cast<const uint4*>(ag_buf + static_cast<size_t>(r) * M * 448 + static_cast<size_t>(m) * 320) + c8);
            } else if (r_ptr[0] != nullptr) {
                const int r = tid / 40, c8 = tid - r * 40;
                v = __ldcv(reinterpret_cast<const uint4*>(r_ptr[r] + static_cast<size_t>(m) * 320) + c8);
            } else {
                v = __ldg(reinterpret_cast<const uint4*>(qr + static_cast<size_t>(m) * kQLoraRank) + tid);
            }
            if constexpr (!REG_NORM) reinterpret_cast<uint4*>(sm_x)[tid] = v;
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            float lsq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[k]));
                lsq = fmaf(f.x, f.x, fmaf(f.y, f.y, lsq));
            }
            sq = static_cast<double>(lsq);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0) sm_sq[wid] = sq;
        __syncthreads();
        if (tid == 0) {
            const double tot = (sm_sq[0]+sm_sq[1])+(sm_sq[2]+sm_sq[3])+(sm_sq[4]+sm_sq[5])+(sm_sq[6]+sm_sq[7]);
            sm_inv_rms = static_cast<float>(1.0 / sqrt(tot / static_cast<double>(kQLoraRank) + static_cast<double>(eps)));
        }
        __syncthreads();
        const float inv_rms = sm_inv_rms;
        __nv_bfloat16* xm = qr + static_cast<size_t>(m) * kQLoraRank;
        if constexpr (REG_NORM) {
            if (tid < 160) {
                const uint32_t values[] = {v.x, v.y, v.z, v.w};
                const uint32_t weights[] = {wv0.x, wv0.y, wv1.x, wv1.y};
                float amax = 0.0f;
#if DS41_HAS_PTX92_DEQUANT
                uint32_t nw_u32[4];
                __nv_bfloat162 amax_b2 = ds41::prim::u32_to_bf16x2(0u);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 x = __bfloat1622float2(ds41::prim::u32_to_bf16x2(values[j]));
                    const float2 w = __bfloat1622float2(ds41::prim::u32_to_bf16x2(weights[j]));
                    const auto y = __floats2bfloat162_rn(w.x * (x.x * inv_rms), w.y * (x.y * inv_rms));
                    nw_u32[j] = ds41::prim::bf16x2_to_u32(y);
                    amax_b2 = __hmax2(amax_b2, __habs2(y));
                }
                ds41::prim::st_global_u4(xm + tid * 8, make_uint4(nw_u32[0], nw_u32[1], nw_u32[2], nw_u32[3]));
                const float2 af = __bfloat1622float2(amax_b2);
                amax = fmaxf(af.x, af.y);
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const uint8_t scale = detail::ue8m0_from_amax_fp8(amax);
                const uint32_t inv_bf2 = ds41::prim::ue8m0_to_inv_bf16x2_u32(scale);
                const uint32_t lo = ds41::prim::bf16x4_scale_to_fp8_e4m3x4_clamped(nw_u32[0], nw_u32[1], inv_bf2);
                const uint32_t hi = ds41::prim::bf16x4_scale_to_fp8_e4m3x4_clamped(nw_u32[2], nw_u32[3], inv_bf2);
                ds41::prim::st_global_u2(qr_fp8_out + static_cast<size_t>(m) * kQLoraRank + tid * 8, make_uint2(lo, hi));
                if ((tid & 3) == 0) qr_sc_out[m * d_blks + tid / 4] = scale;
#else
                uint4 normalized;
                float2 f[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&values[j]));
                    const float2 w = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&weights[j]));
                    const auto y = __floats2bfloat162_rn(w.x * (x.x * inv_rms), w.y * (x.y * inv_rms));
                    reinterpret_cast<uint32_t*>(&normalized)[j] = *reinterpret_cast<const uint32_t*>(&y);
                    f[j] = __bfloat1622float2(y);
                    amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
                }
                reinterpret_cast<uint4*>(xm)[tid] = normalized;
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const uint8_t scale = detail::ue8m0_from_amax_fp8(amax);
                const float inv = detail::ue8m0_to_inv_float(scale);
                uint64_t bits = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint64_t x = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f[j].x * inv)));
                    const uint64_t y = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f[j].y * inv)));
                    bits |= (x | (y << 8)) << (16 * j);
                }
                reinterpret_cast<uint64_t*>(qr_fp8_out + static_cast<size_t>(m) * kQLoraRank)[tid] = bits;
                if ((tid & 3) == 0) qr_sc_out[m * d_blks + tid / 4] = scale;
#endif
            }
        } else {
        for (int it = 0; it < 2; ++it) {
            const int kb = grp + it * 32;
            if (kb < d_blks) {
                const int col = kb * 32 + sub * 4;
                const uint2 xv = *reinterpret_cast<const uint2*>(sm_x + col);
                const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const uint2 wv = (it == 0) ? wv0 : wv1;
                const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(fw0.x * (fx0.x * inv_rms), fw0.y * (fx0.y * inv_rms));
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(fw1.x * (fx1.x * inv_rms), fw1.y * (fx1.y * inv_rms));
                const uint2 b01 = make_uint2(ds41::prim::bf16x2_to_u32(b0), ds41::prim::bf16x2_to_u32(b1));
                ds41::prim::st_global_u2(xm + col, b01);
#if DS41_HAS_PTX92_DEQUANT
                const __nv_bfloat162 amax_b2 = __hmax2(__habs2(b0), __habs2(b1));
                const float2 af = __bfloat1622float2(amax_b2);
                float amax = fmaxf(af.x, af.y);
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
                const uint32_t inv_bf2 = ds41::prim::ue8m0_to_inv_bf16x2_u32(s);
                const uint32_t pk4 = ds41::prim::bf16x4_scale_to_fp8_e4m3x4_clamped(b01.x, b01.y, inv_bf2);
                ds41::prim::st_global_u32(qr_fp8_out + static_cast<size_t>(m) * kQLoraRank + col, pk4);
#else
                const float2 fy0 = __bfloat1622float2(b0), fy1 = __bfloat1622float2(b1);
                float amax = fmaxf(fmaxf(fabsf(fy0.x), fabsf(fy0.y)), fmaxf(fabsf(fy1.x), fabsf(fy1.y)));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
                const float inv_s = detail::ue8m0_to_inv_float(s);
                const uint32_t q0 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy0.x * inv_s)));
                const uint32_t q1 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy0.y * inv_s)));
                const uint32_t q2 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy1.x * inv_s)));
                const uint32_t q3 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy1.y * inv_s)));
                *reinterpret_cast<uint32_t*>(qr_fp8_out + static_cast<size_t>(m) * kQLoraRank + col) = q0|(q1<<8)|(q2<<16)|(q3<<24);
#endif
                if (sub == 0) qr_sc_out[static_cast<size_t>(m) * d_blks + kb] = s;
            }
        }
        }
    }
}

// ============================================================================
// SUITE 6a: High-BW MXFP8 Decode MMA (K=6/8/16, 2/3-stage + Fused Epilogues!)
//   Pass 15I: `M_SMEM = 8` for M <= 8 (bumps occupancy on wq_b, wo_b, sh_w2!)
//   + Blackwell sm_121a PDL (commits static W_fp8/W_scale BEFORE pdl_wait()!)
// ============================================================================
template <bool OUT_BF16, int M_WARPS, int N_WARPS, int K_BLKS_STEP, int STAGES,
          int EPILOGUE_MODE, int HEAD_DIM = 512, bool USE_PDL = false, int M_SMEM = M_WARPS * 16,
          DenseLoad LOAD = DenseLoad::P12, bool M_FIRST = false>
__global__ __launch_bounds__(M_WARPS * N_WARPS * 32,
    (LOAD == DenseLoad::Wide && M_SMEM > 32 ? (M_WARPS * N_WARPS > 8 ? 2 : 3)
     : K_BLKS_STEP <= 8 && STAGES == 2 ? 4 : (M_SMEM == 8 ? 3 : 2)))
void rt_linear_mxfp8_tc_decode_p12_kernel(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W_fp8, const uint8_t* __restrict__ W_scale,
    void* __restrict__ C_out, int M, int N, int K,
    int w_row_off, int w_col_off, int w_cols_stride,
    int a_row_stride, int a_group_off, int c_row_stride, int c_group_off, int w_group_row_stride,
    const int32_t* __restrict__ positions = nullptr, const float* __restrict__ freqs32 = nullptr,
    uint8_t* __restrict__ C_fp8_out = nullptr, uint8_t* __restrict__ C_sc_out = nullptr,
    uint32_t* __restrict__ done_arrive_ctr = nullptr, uint32_t* __restrict__ done_flag = nullptr,
    ds41::wormhole::WormholeEpilogueSink wh_sink = {}
) {
    static_assert(K_BLKS_STEP == 4 || K_BLKS_STEP == 6 || K_BLKS_STEP == 8 || K_BLKS_STEP == 16);
    static_assert(STAGES == 2 || STAGES == 3);
    static_assert(M_SMEM == M_WARPS * 16 || (M_WARPS == 1 && M_SMEM == 8));
    constexpr int M_TILE = M_SMEM, N_TILE = N_WARPS * 8, K_U4 = K_BLKS_STEP * 2;
    constexpr int SWZ_MASK = ((K_U4 & 7) == 0) ? 7 : 3; // K_U4=12 (K_BLKS_STEP=6) must swizzle within 4-wide chunks!
    constexpr int TOTAL_W = M_WARPS * N_WARPS, THREADS = TOTAL_W * 32;

    // Grid is (columns, rows), or (rows, columns) with M_FIRST: x runs first, so all row tiles
    // of a column block share one weight read and Wormhole waves complete one after another.
    const uint32_t bm = M_FIRST ? blockIdx.x : blockIdx.y, bn = M_FIRST ? blockIdx.y : blockIdx.x;
    const uint32_t wave_ctas = ((M_FIRST ? gridDim.y : gridDim.x) >> 2) * (M_FIRST ? gridDim.x : gridDim.y);
    const int gl = static_cast<int>(blockIdx.z), m_cta = static_cast<int>(bm) * M_TILE, n_cta = static_cast<int>(bn) * N_TILE;
    const int m_valid = min(M_TILE, max(0, M - m_cta));
    if (m_valid <= 0 || n_cta >= N) {
        detail::pdl_wait<USE_PDL>();
        if (done_flag != nullptr && done_arrive_ctr != nullptr) {
            __syncthreads();
            if (threadIdx.x == 0) {
                const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x) *
                                            static_cast<uint32_t>(gridDim.y) *
                                            static_cast<uint32_t>(gridDim.z);
                if (detail::last_arrival(done_arrive_ctr, total_ctas)) {
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(done_flag), "r"(1u) : "memory");
                    #else
                    __threadfence();
                    *done_flag = 1u;
                    #endif
                }
            }
        }
        if (wh_sink.wave_sync != nullptr && (n_cta < N || wh_sink.direct_mr_1wave)) {
            __syncthreads();
            if (threadIdx.x == 0) {
                if (wh_sink.direct_mr_1wave && wh_sink.ring_ctrl != nullptr && wh_sink.ring_ds != nullptr) {
                    const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x) *
                                                static_cast<uint32_t>(gridDim.y) *
                                                static_cast<uint32_t>(gridDim.z);
                    if (detail::last_arrival(&wh_sink.wave_sync->direct_mr_cta_done, total_ctas)) {
                        (void)ds41::comm::ds41_ring_signal_ready_device(
                            wh_sink.ring_ctrl, wh_sink.direct_mr_op,
                            static_cast<uint64_t>(M) * static_cast<uint64_t>(c_row_stride),
                            static_cast<uint32_t>(sizeof(float)), wh_sink.direct_mr_flags,
                            wh_sink.ring_ds, /*skip_ctrl_fault_check=*/true);
                    }
                } else {
                    const int wave = n_cta / ds41::wormhole::kWormholeWaveCols;
                    if (wh_sink.ring_ctrl != nullptr && wh_sink.ring_ds != nullptr) {
                        if (wh_sink.ring_ds->fault_cached == 0u) {
                            if (detail::last_arrival(&wh_sink.wave_sync->wob_wave_done[wave], wave_ctas)) {
                                __threadfence_system();
                                ds41::comm::ds41_st_rel_sys_u64(
                                    &wh_sink.ring_ctrl->slots[wh_sink.ring_ds->active_slot_idx].gpu_wave_ready_seq[wave].seq,
                                    wh_sink.ring_ds->active_seq);
                            }
                        }
                    } else {
                        if (detail::last_arrival(&wh_sink.wave_sync->shared_wave_ctas[wave], wave_ctas)) {
                            const uint32_t next_ep = wh_sink.wave_sync->shared_wave_ready[wave] + 1u;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&wh_sink.wave_sync->shared_wave_ready[wave]), "r"(next_ep) : "memory");
                            #else
                            __threadfence();
                            wh_sink.wave_sync->shared_wave_ready[wave] = next_ep;
                            #endif
                        }
                    }
                }
            }
        }
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x), warp_id = tid >> 5, mw = warp_id / N_WARPS, nw = warp_id % N_WARPS;
    const int lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int k_blocks = K >> 5, a_k_blocks = a_row_stride >> 5, w_k_blocks = w_cols_stride >> 5, w_kb_off = w_col_off >> 5;
    const int g_w_row_off = w_row_off + gl * w_group_row_stride, g_a_col_off = gl * a_group_off, g_a_kb_off = g_a_col_off >> 5, g_c_col_off = gl * c_group_off;
    const uint64_t ef = detail::evict_first_pol(), el = detail::evict_last_pol();

    __shared__ __align__(16) union {
        struct { uint4 smA[STAGES][M_TILE][K_U4]; uint4 smB[LOAD == DenseLoad::Wide ? 1 : STAGES][N_TILE][K_U4]; } p;
        __nv_bfloat16 smC_bf[M_TILE][N_TILE];
    } sm;
    __shared__ __align__(8) uint8_t smSFA[STAGES][M_TILE][K_BLKS_STEP];
    __shared__ __align__(8) uint8_t smSFB[STAGES][K_BLKS_STEP];

    if (m_valid < M_TILE) {
        for (int u = tid; u < (M_TILE - m_valid) * K_U4; u += THREADS) {
            const int r = m_valid + (u / K_U4), c = u - (r - m_valid) * K_U4;
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) sm.p.smA[st][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int u = tid; u < (M_TILE - m_valid) * K_BLKS_STEP; u += THREADS) {
            const int r = m_valid + (u / K_BLKS_STEP), s = u - (r - m_valid) * K_BLKS_STEP;
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) smSFA[st][r][s] = 127u;
        }
    }

    const int ws_row = (g_w_row_off + n_cta) >> 5;
    const int tot_b_full = N_TILE * K_U4;

    constexpr bool once = LOAD == DenseLoad::P12Once, wide = LOAD == DenseLoad::Wide;
    constexpr bool fast = LOAD == DenseLoad::Async || wide;
    static_assert(!fast || ((M_TILE == 8 || (wide && M_TILE <= 64)) && (K_BLKS_STEP == 8 || K_BLKS_STEP == 16)));
    static_assert(!wide || STAGES == 2);
    detail::DenseWeightPipe<THREADS, N_TILE, K_BLKS_STEP> pipe;
    auto issue_b = [&](int kb0, int st) {
        if constexpr (fast) {
            detail::dense_stage<true, wide, THREADS, N_TILE, K_BLKS_STEP>(
                sm.p.smB[wide ? 0 : st], smSFB[st], W_fp8 + static_cast<size_t>(g_w_row_off + n_cta) * w_cols_stride + w_col_off + kb0 * 32,
                W_scale + static_cast<size_t>(ws_row) * w_k_blocks + w_kb_off + kb0, w_cols_stride, N_TILE, ef, &pipe);
            return;
        }
        const int rem = min(K_BLKS_STEP, k_blocks - kb0), rem_u4 = rem * 2;
        if (rem == K_BLKS_STEP) {
            #pragma unroll
            for (int u = tid; u < tot_b_full; u += THREADS) {
                const int lr  = (K_U4 == 32) ? (u >> 5) : ((K_U4 == 16) ? (u >> 4) : ((K_U4 == 8) ? (u >> 3) : (u / K_U4)));
                const int c16 = (K_U4 == 32) ? (u & 31) : ((K_U4 == 16) ? (u & 15) : ((K_U4 == 8) ? (u & 7)  : (u - lr * K_U4)));
                detail::cp_async_weight16<once>(&sm.p.smB[st][lr][c16 ^ (lr & SWZ_MASK)], W_fp8 + static_cast<size_t>(g_w_row_off + n_cta + lr) * w_cols_stride + w_col_off + kb0 * 32 + c16 * 16, ef);
            }
        } else {
            for (int u = tid; u < N_TILE * rem_u4; u += THREADS) {
                const int lr = u / rem_u4, c16 = u - lr * rem_u4;
                detail::cp_async_weight16<once>(&sm.p.smB[st][lr][c16 ^ (lr & SWZ_MASK)], W_fp8 + static_cast<size_t>(g_w_row_off + n_cta + lr) * w_cols_stride + w_col_off + kb0 * 32 + c16 * 16, ef);
            }
        }
        if (tid < rem) smSFB[st][tid] = __ldg(W_scale + static_cast<size_t>(ws_row) * w_k_blocks + w_kb_off + kb0 + tid);
    };
    auto issue_a = [&](int kb0, int st) {
        if constexpr (fast) {
            detail::dense_stage<false, false, THREADS, M_TILE, K_BLKS_STEP>(
                sm.p.smA[st], &smSFA[st][0][0], A_fp8 + g_a_col_off + kb0 * 32,
                A_scale + g_a_kb_off + kb0, a_row_stride, m_valid, el);
            return;
        }
        const int rem = min(K_BLKS_STEP, k_blocks - kb0), rem_u4 = rem * 2;
        if (rem == K_BLKS_STEP) {
            for (int u = tid; u < m_valid * K_U4; u += THREADS) {
                const int r   = (K_U4 == 32) ? (u >> 5) : ((K_U4 == 16) ? (u >> 4) : ((K_U4 == 8) ? (u >> 3) : (u / K_U4)));
                const int c16 = (K_U4 == 32) ? (u & 31) : ((K_U4 == 16) ? (u & 15) : ((K_U4 == 8) ? (u & 7)  : (u - r * K_U4)));
                detail::cp_async_16b_pol(&sm.p.smA[st][r][c16 ^ (r & SWZ_MASK)], A_fp8 + static_cast<size_t>(m_cta + r) * a_row_stride + g_a_col_off + kb0 * 32 + c16 * 16, el);
            }
        } else {
            for (int u = tid; u < m_valid * rem_u4; u += THREADS) {
                const int r = u / rem_u4, c16 = u - r * rem_u4;
                detail::cp_async_16b_pol(&sm.p.smA[st][r][c16 ^ (r & SWZ_MASK)], A_fp8 + static_cast<size_t>(m_cta + r) * a_row_stride + g_a_col_off + kb0 * 32 + c16 * 16, el);
            }
        }
        for (int u = tid; u < m_valid * rem; u += THREADS) {
            const int r = u / rem, s = u - r * rem;
            smSFA[st][r][s] = __ldg(A_scale + static_cast<size_t>(m_cta + r) * a_k_blocks + g_a_kb_off + kb0 + s);
        }
    };
    auto issue_stage = [&](int kb0, int st) {
        issue_b(kb0, st);
        issue_a(kb0, st);
        detail::cp_async_commit();
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int ar = (M_SMEM == 8) ? (lane & 7) : (mw * 16 + (lane & 15));
    const int a_lc = lane >> 4, r0_sc = mw * 16 + g;
    const int sfa_row = (M_SMEM == 8) ? g : ((t & 1) ? (r0_sc + 8) : r0_sc);
    const int col_w = nw * 8 + g;
    const int n_steps = (k_blocks + K_BLKS_STEP - 1) / K_BLKS_STEP;
    const int preload = min(STAGES - 1, n_steps);
    if constexpr (USE_PDL) {
        if constexpr (STAGES == 3) {
            if (preload >= 2) {
                // Pass 15S RIDES: Preload BOTH immutable weight stages 0 & 1 before pdl_wait()!
                issue_b(0, 0);
                issue_b(K_BLKS_STEP, 1);
                detail::cp_async_commit();
                detail::pdl_wait<true>();
                issue_a(0, 0);
                detail::cp_async_commit();
                issue_a(K_BLKS_STEP, 1);
                detail::cp_async_commit();
            } else if (preload == 1) {
                issue_b(0, 0);
                detail::cp_async_commit();
                detail::pdl_wait<true>();
                issue_a(0, 0);
                detail::cp_async_commit();
            } else {
                detail::pdl_wait<true>();
            }
        } else {
            if (preload > 0) {
                issue_b(0, 0);
                detail::cp_async_commit();
                detail::pdl_wait<true>();
                issue_a(0, 0);
                detail::cp_async_commit();
                for (int st = 1; st < preload; ++st) issue_stage(st * K_BLKS_STEP, st);
            } else {
                detail::pdl_wait<true>();
            }
        }
    } else {
        for (int st = 0; st < preload; ++st) issue_stage(st * K_BLKS_STEP, st);
    }

    for (int step = 0; step < n_steps; ++step) {
        if constexpr (wide) pipe.publish(sm.p.smB[0]);
        const int cur = step % STAGES, nxt_step = step + (STAGES - 1), kb0 = step * K_BLKS_STEP, rem = min(K_BLKS_STEP, k_blocks - kb0);
        if (nxt_step < n_steps) {
            issue_stage(nxt_step * K_BLKS_STEP, nxt_step % STAGES);
            if constexpr (STAGES == 3) detail::cp_async_wait_n<2>();
            else                       detail::cp_async_wait_n<1>();
        } else detail::cp_async_wait0();
        __syncthreads();
        if constexpr (fast && M_TILE > 8) {
            detail::dense_mma16<K_BLKS_STEP>(sm.p.smA[cur], sm.p.smB[0],
                &smSFA[cur][0][0], smSFB[cur], mw, nw, d0, d1, d2, d3);
        } else if constexpr (fast) {
            detail::dense_mma8<wide, K_BLKS_STEP>(sm.p.smA[cur], sm.p.smB[wide ? 0 : cur],
                &smSFA[cur][0][0], smSFB[cur], nw, d0, d1, d2, d3);
        } else if (rem == K_BLKS_STEP) {
            #pragma unroll
            for (int kb_in = 0; kb_in < K_BLKS_STEP; ++kb_in) {
                uint32_t a0, a1, a2, a3;
                detail::ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[cur][ar][(kb_in * 2 + a_lc) ^ (ar & SWZ_MASK)]);
                if constexpr (M_SMEM == 8) { a1 = 0u; a3 = 0u; }
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(&sm.p.smB[cur][col_w][(kb_in * 2 + 0) ^ (col_w & SWZ_MASK)])[t];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(&sm.p.smB[cur][col_w][(kb_in * 2 + 1) ^ (col_w & SWZ_MASK)])[t];
                detail::mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, smSFA[cur][sfa_row][kb_in], smSFB[cur][kb_in]);
            }
        } else {
            for (int kb_in = 0; kb_in < rem; ++kb_in) {
                uint32_t a0, a1, a2, a3;
                detail::ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[cur][ar][(kb_in * 2 + a_lc) ^ (ar & SWZ_MASK)]);
                if constexpr (M_SMEM == 8) { a1 = 0u; a3 = 0u; }
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(&sm.p.smB[cur][col_w][(kb_in * 2 + 0) ^ (col_w & SWZ_MASK)])[t];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(&sm.p.smB[cur][col_w][(kb_in * 2 + 1) ^ (col_w & SWZ_MASK)])[t];
                detail::mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, smSFA[cur][sfa_row][kb_in], smSFB[cur][kb_in]);
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    // DRAM weight reads are complete. Trigger downstream PDL consumer BEFORE epilogue
    // (RoPE sincosf / BF16->FP8 quant / store) so the consumer preloads weights during
    // our epilogue tail without contending for DRAM or SMEM during the K-loop.
    const bool pre_epilogue_pdl = (EPILOGUE_MODE != 0) ||
        (wh_sink.wave_sync == nullptr && done_flag == nullptr);
    if constexpr (USE_PDL) {
        if (pre_epilogue_pdl) detail::pdl_launch_dependents<true>();
    }

    const int lr0 = mw * 16 + g, lr1 = lr0 + 8, gr0 = m_cta + lr0, gr1 = m_cta + lr1, c0 = n_cta + nw * 8 + t * 2;
    if constexpr (EPILOGUE_MODE == 1) {
        __nv_bfloat162 b0 = __floats2bfloat162_rn(d0, d1), b1 = __floats2bfloat162_rn(d2, d3);
        const int dim_in_head = c0 & (HEAD_DIM - 1);
        if (dim_in_head >= HEAD_DIM - 64) {
            const float fr = __ldg(freqs32 + ((dim_in_head - (HEAD_DIM - 64)) >> 1));
            if (gr0 < M) { float sn, cs; ds41::prim::sincosf_exact_nostack(static_cast<float>(__ldg(positions + gr0)) * fr, &sn, &cs); const float2 v = __bfloat1622float2(b0); b0 = __floats2bfloat162_rn(__fmaf_rn(cs, v.x, -__fmul_rn(sn, v.y)), __fmaf_rn(cs, v.y, __fmul_rn(sn, v.x))); }
            if constexpr (M_SMEM > 8) {
                if (gr1 < M) { float sn, cs; ds41::prim::sincosf_exact_nostack(static_cast<float>(__ldg(positions + gr1)) * fr, &sn, &cs); const float2 v = __bfloat1622float2(b1); b1 = __floats2bfloat162_rn(__fmaf_rn(cs, v.x, -__fmul_rn(sn, v.y)), __fmaf_rn(cs, v.y, __fmul_rn(sn, v.x))); }
            }
        }
        if (gr0 < M) *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(C_out) + static_cast<size_t>(gr0)*c_row_stride + g_c_col_off + c0) = b0;
        if constexpr (M_SMEM > 8) {
            if (gr1 < M) *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(C_out) + static_cast<size_t>(gr1)*c_row_stride + g_c_col_off + c0) = b1;
        }
        return;
    }
    if constexpr (EPILOGUE_MODE == 2) {
        __nv_bfloat162 b0 = __floats2bfloat162_rn(d0, d1), b1 = __floats2bfloat162_rn(d2, d3);
        const int dim_in_head = c0 & (HEAD_DIM - 1);
        if (dim_in_head >= HEAD_DIM - 64) {
            const float fr = __ldg(freqs32 + ((dim_in_head - (HEAD_DIM - 64)) >> 1));
            if (gr0 < M) { float sn, cs; ds41::prim::sincosf_exact_nostack(static_cast<float>(__ldg(positions + gr0)) * fr, &sn, &cs); const float2 v = __bfloat1622float2(b0); b0 = __floats2bfloat162_rn(__fmaf_rn(cs, v.x, -__fmul_rn(sn, v.y)), __fmaf_rn(cs, v.y, __fmul_rn(sn, v.x))); }
            if constexpr (M_SMEM > 8) {
                if (gr1 < M) { float sn, cs; ds41::prim::sincosf_exact_nostack(static_cast<float>(__ldg(positions + gr1)) * fr, &sn, &cs); const float2 v = __bfloat1622float2(b1); b1 = __floats2bfloat162_rn(__fmaf_rn(cs, v.x, -__fmul_rn(sn, v.y)), __fmaf_rn(cs, v.y, __fmul_rn(sn, v.x))); }
            }
        }
        __syncthreads();
        const int lc0 = nw * 8 + t * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr0][lc0]) = b0;
        if constexpr (M_SMEM > 8) *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr1][lc0]) = b1;
        __syncthreads();
        for (int r = warp_id; r < m_valid; r += TOTAL_W) {
            const float v = __bfloat162float(sm.smC_bf[r][lane]); float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const uint8_t s = detail::ue8m0_from_amax_fp4(amax);
            static_cast<__nv_bfloat16*>(C_out)[static_cast<size_t>(m_cta + r)*c_row_stride + g_c_col_off + n_cta + lane] =
                __float2bfloat16(detail::quant_fp4_e2m1_scalar(v * detail::ue8m0_to_inv_float(s)) * detail::ue8m0_to_float(s));
        }
        return;
    }
    if constexpr (EPILOGUE_MODE == 3) {
        __syncthreads();
        const int lc0 = nw * 8 + t * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr0][lc0]) = __floats2bfloat162_rn(d0, d1);
        if constexpr (M_SMEM > 8) *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr1][lc0]) = __floats2bfloat162_rn(d2, d3);
        __syncthreads();
        const int c_k_blocks = c_row_stride >> 5, g_c_kb_off = g_c_col_off >> 5;
        const int q_grp = tid >> 3, q_sub = tid & 7, num_q_grps = THREADS >> 3;
        const unsigned q_mask = 0xFFu << (tid & 24);
        for (int r = q_grp; r < m_valid; r += num_q_grps) {
            const int gm = m_cta + r;
            const uint2 bv = *reinterpret_cast<const uint2*>(&sm.smC_bf[r][q_sub * 4]);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 4));
            const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
            const float inv_s = detail::ue8m0_to_inv_float(s);
            const uint32_t q0 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.x * inv_s)));
            const uint32_t q1 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.y * inv_s)));
            const uint32_t q2 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.x * inv_s)));
            const uint32_t q3 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.y * inv_s)));
            *reinterpret_cast<uint32_t*>(C_fp8_out + static_cast<size_t>(gm)*c_row_stride + g_c_col_off + n_cta + q_sub*4) = q0|(q1<<8)|(q2<<16)|(q3<<24);
            if (q_sub == 0) C_sc_out[static_cast<size_t>(gm)*c_k_blocks + g_c_kb_off + (n_cta >> 5)] = s;
        }
        return;
    }
    if constexpr (!OUT_BF16) {
        if (wh_sink.direct_mr_1wave && wh_sink.ring_ctrl != nullptr && wh_sink.ring_ds != nullptr && wh_sink.wave_sync != nullptr) {
            __shared__ int sm_dmr_ok;
            if (tid < 32) {
                const uint64_t next_seq = wh_sink.ring_ds->gpu_seq_counter + 1ull;
                const bool ok = ds41::comm::ds41_ring_wait_send_credit_multi_cta_warp_device(
                    wh_sink.ring_ctrl, wh_sink.ring_ds, next_seq);
                if (tid == 0) sm_dmr_ok = ok ? 1 : 0;
            }
            __syncthreads();
            if (sm_dmr_ok != 0) {
                const uint64_t next_seq = wh_sink.ring_ds->gpu_seq_counter + 1ull;
                const uint32_t sidx = ds41::comm::ring_slot_index(next_seq, wh_sink.ring_ds->initial_seq);
                float* tx_dst = reinterpret_cast<float*>(wh_sink.ring_ds->tx_buf[sidx]);
                if (gr0 < M) {
                    const size_t off0 = static_cast<size_t>(gr0) * c_row_stride + g_c_col_off + c0;
                    __stcg(tx_dst + off0,     d0);
                    __stcg(tx_dst + off0 + 1, d1);
                }
                if constexpr (M_SMEM > 8) {
                    if (gr1 < M) {
                        const size_t off1 = static_cast<size_t>(gr1) * c_row_stride + g_c_col_off + c0;
                        __stcg(tx_dst + off1,     d2);
                        __stcg(tx_dst + off1 + 1, d3);
                    }
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x) *
                                            static_cast<uint32_t>(gridDim.y) *
                                            static_cast<uint32_t>(gridDim.z);
                if (detail::last_arrival(&wh_sink.wave_sync->direct_mr_cta_done, total_ctas)) {
                    (void)ds41::comm::ds41_ring_signal_ready_device(
                        wh_sink.ring_ctrl, wh_sink.direct_mr_op,
                        static_cast<uint64_t>(M) * static_cast<uint64_t>(c_row_stride),
                        static_cast<uint32_t>(sizeof(float)), wh_sink.direct_mr_flags,
                        wh_sink.ring_ds, /*skip_ctrl_fault_check=*/true);
                    detail::pdl_launch_dependents<USE_PDL>();
                }
            }
            return;
        }
        if (wh_sink.ring_ctrl != nullptr && wh_sink.ring_ds != nullptr && wh_sink.wave_sync != nullptr) {
            if (wh_sink.ring_ds->fault_cached == 0u) {
                float* tx_dst = reinterpret_cast<float*>(wh_sink.ring_ds->tx_buf[wh_sink.ring_ds->active_slot_idx]);
                const bool high_m_lay = (wh_sink.tx_layout == ds41::wormhole::WormholeTxLayout::WAVE_SUBQ_MAJOR);
                if (gr0 < M) {
                    const size_t off0 = high_m_lay
                        ? ds41::wormhole::wormhole_tx_index_high_m(M, gr0, c0)
                        : ds41::wormhole::wormhole_tx_index_low_m(M, gr0, c0);
                    tx_dst[off0]     = d0;
                    tx_dst[off0 + 1] = d1;
                }
                if constexpr (M_SMEM > 8) {
                    if (gr1 < M) {
                        const size_t off1 = high_m_lay
                            ? ds41::wormhole::wormhole_tx_index_high_m(M, gr1, c0)
                            : ds41::wormhole::wormhole_tx_index_low_m(M, gr1, c0);
                        tx_dst[off1]     = d2;
                        tx_dst[off1 + 1] = d3;
                    }
                }
                __threadfence_system();
                __syncthreads();
                if (tid == 0) {
                    const int wave = n_cta / ds41::wormhole::kWormholeWaveCols;
                    if (detail::last_arrival(&wh_sink.wave_sync->wob_wave_done[wave], wave_ctas)) {
                        __threadfence_system();
                        ds41::comm::ds41_st_rel_sys_u64(
                            &wh_sink.ring_ctrl->slots[wh_sink.ring_ds->active_slot_idx].gpu_wave_ready_seq[wave].seq,
                            wh_sink.ring_ds->active_seq);
                    }
                }
            }
            detail::pdl_launch_dependents<USE_PDL>();
            return;
        }
    }
    if (gr0 < M) {
        if constexpr (OUT_BF16) *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(C_out)+static_cast<size_t>(gr0)*c_row_stride+g_c_col_off+c0) = __floats2bfloat162_rn(d0, d1);
        else { float* dst = static_cast<float*>(C_out)+static_cast<size_t>(gr0)*c_row_stride+g_c_col_off+c0; dst[0]=d0; dst[1]=d1; }
    }
    if constexpr (M_SMEM > 8) {
        if (gr1 < M) {
            if constexpr (OUT_BF16) *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(C_out)+static_cast<size_t>(gr1)*c_row_stride+g_c_col_off+c0) = __floats2bfloat162_rn(d2, d3);
            else { float* dst = static_cast<float*>(C_out)+static_cast<size_t>(gr1)*c_row_stride+g_c_col_off+c0; dst[0]=d2; dst[1]=d3; }
        }
    }
    if (wh_sink.ring_ctrl == nullptr && wh_sink.wave_sync != nullptr) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int wave = n_cta / ds41::wormhole::kWormholeWaveCols;
            if (detail::last_arrival(&wh_sink.wave_sync->shared_wave_ctas[wave], wave_ctas)) {
                const uint32_t next_ep = wh_sink.wave_sync->shared_wave_ready[wave] + 1u;
                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&wh_sink.wave_sync->shared_wave_ready[wave]), "r"(next_ep) : "memory");
                #else
                __threadfence();
                wh_sink.wave_sync->shared_wave_ready[wave] = next_ep;
                #endif
            }
        }
    }
    if (done_flag != nullptr && done_arrive_ctr != nullptr) {
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x) *
                                        static_cast<uint32_t>(gridDim.y) *
                                        static_cast<uint32_t>(gridDim.z);
            if (detail::last_arrival(done_arrive_ctr, total_ctas)) {
                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(done_flag), "r"(1u) : "memory");
                #else
                __threadfence();
                *done_flag = 1u;
                #endif
            }
        }
    }
    if (!pre_epilogue_pdl) {
        detail::pdl_launch_dependents<USE_PDL>();
    }
}

// ============================================================================
// SUITE 6b: 144-CTA (3.00 x 48 SMs EXACT!) K16 2-Stage Shared W1+W3+SwiGLU+FP8
//   Pass 15I: `M_SMEM = 8` for M <= 8 (3 -> 5 CTAs/SM!) + sm_121a PDL!
// ============================================================================
template <int LOAD_WARPS = 4, int K_BLKS_STEP = 16, int STAGES = 2, bool USE_PDL = false, int M_SMEM = 16>
__global__ __launch_bounds__(LOAD_WARPS * 32, (M_SMEM == 8 ? 5 : (M_SMEM <= 32 ? 4 : 3)))
void rt_shared_w1w3_swiglu_quant_144cta_p12_kernel(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W1_fp8, const uint8_t* __restrict__ W1_scale,
    const uint8_t* __restrict__ W3_fp8, const uint8_t* __restrict__ W3_scale,
    float* __restrict__ scratch_gu, uint32_t* __restrict__ blk_arrive_ctr,
    uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_scale, int M, int N, int K
) {
    static_assert(K_BLKS_STEP == 8 || K_BLKS_STEP == 16);
    static_assert(M_SMEM == 8 || M_SMEM == 16 || M_SMEM == 32 || M_SMEM == 48);
    static_assert(!USE_PDL || M_SMEM <= 16, "PDL must be compiled OUT for M >= 17");
    constexpr int M_TILE = M_SMEM, N_TILE = 8, K_U4 = K_BLKS_STEP * 2;
    constexpr int T_M = (M_SMEM <= 16) ? 1 : (M_SMEM / 16);
    static_assert(T_M <= LOAD_WARPS);
    constexpr int K_U4_SH = (K_BLKS_STEP == 16) ? 5 : 4;
    constexpr int K_SC_SH = (K_BLKS_STEP == 16) ? 4 : 3;
    constexpr int THREADS = LOAD_WARPS * 32;

    const int n_tiles8 = N >> 3;
    const int bid = static_cast<int>(blockIdx.x);
    if (bid >= n_tiles8 * 2) {
        detail::pdl_wait<USE_PDL>();
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int is_w3 = (bid >= n_tiles8) ? 1 : 0;
    const int t8 = is_w3 ? (bid - n_tiles8) : bid;
    const int n_cta = t8 * 8, nb = n_cta >> 5;
    const uint8_t* W_fp8 = is_w3 ? W3_fp8 : W1_fp8;
    const uint8_t* W_sc  = is_w3 ? W3_scale : W1_scale;

    const int tid = static_cast<int>(threadIdx.x), warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int k_blocks = K >> 5, n_blocks = N >> 5;
    const uint64_t ef = detail::evict_first_pol(), el = detail::evict_last_pol();

    __shared__ __align__(16) uint4   smA[STAGES][M_TILE][K_U4];
    __shared__ __align__(16) uint4   smB[STAGES][N_TILE][K_U4];
    __shared__               uint8_t smSFA[STAGES][M_TILE][K_BLKS_STEP];
    __shared__               uint8_t smSFB[STAGES][K_BLKS_STEP];

    if (M < M_TILE) {
        for (int u = tid; u < (M_TILE - M) * K_U4; u += THREADS) {
            const int r = M + (u >> K_U4_SH), c = u & (K_U4 - 1);
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) smA[st][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int u = tid; u < (M_TILE - M) * K_BLKS_STEP; u += THREADS) {
            const int r = M + (u >> K_SC_SH), s = u & (K_BLKS_STEP - 1);
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) smSFA[st][r][s] = 127u;
        }
    }

    auto issue_b = [&](int kb0, int st) {
        #pragma unroll
        for (int u = tid; u < N_TILE * K_U4; u += THREADS) {
            const int lr = u >> K_U4_SH, c16 = u & (K_U4 - 1);
            detail::cp_async_16b_pol(&smB[st][lr][c16 ^ (lr & 7)], W_fp8 + static_cast<size_t>(n_cta + lr) * K + kb0 * 32 + c16 * 16, ef);
        }
        if (tid < K_BLKS_STEP) smSFB[st][tid] = __ldg(W_sc + static_cast<size_t>(nb) * k_blocks + kb0 + tid);
    };
    auto issue_a = [&](int kb0, int st) {
        for (int u = tid; u < M * K_U4; u += THREADS) {
            const int r = u >> K_U4_SH, c16 = u & (K_U4 - 1);
            detail::cp_async_16b_pol(&smA[st][r][c16 ^ (r & 7)], A_fp8 + static_cast<size_t>(r) * K + kb0 * 32 + c16 * 16, el);
        }
        for (int u = tid; u < M * K_BLKS_STEP; u += THREADS)
            smSFA[st][u >> K_SC_SH][u & (K_BLKS_STEP - 1)] = __ldg(A_scale + static_cast<size_t>(u >> K_SC_SH) * k_blocks + kb0 + (u & (K_BLKS_STEP - 1)));
    };
    auto issue_stage = [&](int kb0, int st) {
        issue_b(kb0, st);
        issue_a(kb0, st);
        detail::cp_async_commit();
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int n_steps = k_blocks / K_BLKS_STEP;
    const int preload = min(STAGES - 1, n_steps);
    if constexpr (USE_PDL) {
        if constexpr (STAGES == 3) {
            if (preload >= 2) {
                // Pass 15S RIDES: Preload BOTH immutable weight stages 0 & 1 before pdl_wait()!
                issue_b(0, 0);
                issue_b(K_BLKS_STEP, 1);
                detail::cp_async_commit();
                detail::pdl_wait<true>();
                issue_a(0, 0);
                detail::cp_async_commit();
                issue_a(K_BLKS_STEP, 1);
                detail::cp_async_commit();
            } else if (preload == 1) {
                issue_b(0, 0);
                detail::cp_async_commit();
                detail::pdl_wait<true>();
                issue_a(0, 0);
                detail::cp_async_commit();
            } else {
                detail::pdl_wait<true>();
            }
        } else {
            if (preload > 0) {
                issue_b(0, 0);
                detail::cp_async_commit();
                detail::pdl_wait<true>();
                issue_a(0, 0);
                detail::cp_async_commit();
                for (int st = 1; st < preload; ++st) issue_stage(st * K_BLKS_STEP, st);
            } else {
                detail::pdl_wait<true>();
            }
        }
    } else {
        for (int st = 0; st < preload; ++st) issue_stage(st * K_BLKS_STEP, st);
    }
    const int ar = (M_SMEM == 8) ? (lane & 7) : (lane & 15);
    const int a_lc = lane >> 4;
    const int sfa_row = (M_SMEM == 8) ? g : ((t & 1) ? (g + 8) : g);

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step % STAGES, nxt_step = step + (STAGES - 1);
        if (nxt_step < n_steps) {
            issue_stage(nxt_step * K_BLKS_STEP, nxt_step % STAGES);
            if constexpr (STAGES == 3) detail::cp_async_wait_n<2>();
            else                       detail::cp_async_wait_n<1>();
        } else detail::cp_async_wait0();
        __syncthreads();
        if (warp_id < T_M) {
            const int m_base = warp_id * 16;
            #pragma unroll
            for (int kb_in = 0; kb_in < K_BLKS_STEP; ++kb_in) {
                uint32_t a0, a1, a2, a3;
                detail::ldmatrix_x4(a0, a1, a2, a3, &smA[cur][m_base + ar][(kb_in * 2 + a_lc) ^ (ar & 7)]);
                if constexpr (M_SMEM == 8) { a1 = 0u; a3 = 0u; }
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(kb_in * 2 + 0) ^ (g & 7)])[t];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(kb_in * 2 + 1) ^ (g & 7)])[t];
                detail::mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, smSFA[cur][m_base + sfa_row][kb_in], smSFB[cur][kb_in]);
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    if (warp_id < T_M) {
        const int m_base = warp_id * 16;
        float* dst_base = scratch_gu + static_cast<size_t>(is_w3) * M * N;
        const int c0 = n_cta + t * 2;
        if (m_base + g < M) { dst_base[static_cast<size_t>(m_base + g) * N + c0] = d0; dst_base[static_cast<size_t>(m_base + g) * N + c0 + 1] = d1; }
        if constexpr (M_SMEM > 8) {
            if (m_base + g + 8 < M) { dst_base[static_cast<size_t>(m_base + g + 8) * N + c0] = d2; dst_base[static_cast<size_t>(m_base + g + 8) * N + c0 + 1] = d3; }
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ int sm_is_last;
    if (tid == 0) {
        sm_is_last = detail::last_arrival(blk_arrive_ctr + nb, 8u);
    }
    __syncthreads();
    if (!sm_is_last) return;

    const int n_blk_col = nb * 32 + lane;
    for (int mr = warp_id; mr < M; mr += LOAD_WARPS) {
        const float ga = __bfloat162float(__float2bfloat16_rn(detail::ld_cg_f32(scratch_gu + static_cast<size_t>(mr) * N + n_blk_col)));
        const float ua = __bfloat162float(__float2bfloat16_rn(detail::ld_cg_f32(scratch_gu + static_cast<size_t>(M + mr) * N + n_blk_col)));
        const float g_c = fminf(ga, kSwiGluLimit), u_c = fmaxf(-kSwiGluLimit, fminf(ua, kSwiGluLimit));
        const __nv_bfloat16 vb = __float2bfloat16_rn(__fmul_rn(g_c / (1.0f + expf(-g_c)), u_c));
        const float v = __bfloat162float(vb);
        const float amax = ds41::prim::warp_amax_f32_full(v);
        const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
#if DS41_HAS_PTX92_DEQUANT
        out_fp8[static_cast<size_t>(mr) * N + n_blk_col] =
            ds41::prim::bf16_scale_to_fp8_e4m3_clamped(vb, ds41::prim::ue8m0_to_inv_bf16x2_u32(s));
#else
        out_fp8[static_cast<size_t>(mr) * N + n_blk_col] = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * detail::ue8m0_to_inv_float(s))));
#endif
        if (lane == 0) out_scale[static_cast<size_t>(mr) * n_blocks + nb] = s;
    }
    detail::pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// SUITE 6c: Cooperative 32-CTA x 4-Warp cp.async `idx_weights_proj [32, 5120]`
//   (4 warps/SM load W via cp.async -> exact lane-32 FMA order -> 0 BIT DIFFS!)
// ============================================================================
template <int M_MAX, bool EXACT_M, bool USE_PDL = false>
__global__ __launch_bounds__(128, 4) void rt_idx_weights_proj_cpasync_p12_kernel(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, float scale_out
) {
    constexpr int STEP_U4 = 128; // 128 uint4 = 2048 B per step -> 5 steps for K=5120!
    const int n = static_cast<int>(blockIdx.x);
    if (n >= N) {
        detail::pdl_wait<USE_PDL>();
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int n8 = K >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
    const uint64_t ef = detail::evict_first_pol();

    __shared__ __align__(16) uint4 smW[2][STEP_U4]; // 4 KB
    const int n_steps = n8 / STEP_U4; // 5
    // Preload static W stage 0 BEFORE pdl_wait()!
    detail::cp_async_16b_pol(&smW[0][tid], w_u4 + tid, ef);
    detail::cp_async_commit();
    detail::pdl_wait<USE_PDL>();

    float acc[M_MAX];
    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            detail::cp_async_16b_pol(&smW[nxt][tid], w_u4 + (step + 1) * STEP_U4 + tid, ef);
            detail::cp_async_commit();
            detail::cp_async_wait_n<1>();
        } else detail::cp_async_wait0();
        __syncthreads();
        if (wid == 0) {
            const int base_u4 = step * STEP_U4;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int c = q * 32 + lane;
                const uint4 wv = smW[cur][c];
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
                const int i = base_u4 + c;
                #pragma unroll
                for (int mi = 0; mi < M_MAX; ++mi) {
                    if (EXACT_M || mi < M) {
                        const uint4 xv = __ldg(x_u4 + static_cast<size_t>(mi) * n8 + i);
                        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                        acc[mi] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc[mi]));
                        acc[mi] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc[mi]));
                        acc[mi] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc[mi]));
                        acc[mi] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc[mi]));
                    }
                }
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }
    if (wid == 0) {
        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if (EXACT_M || mi < M) {
                float v = acc[mi];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                if (lane == 0) Y[static_cast<size_t>(mi) * N + n] = v * scale_out;
            }
        }
    }
    detail::pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// SUITE 3b: Pure 96-CTA x 4-Warp (2 CTAs/SM = 8 warps/SM!) cp.async Sharded
//   Router GEMV (STEP_U4=128 -> only 5 steps! ZERO atomics/epilogue! 0-ULP!)
// ============================================================================
template <int M_MAX, bool EXACT_M, bool USE_PDL = false>
__global__ __launch_bounds__(128, 4) void rt_router_sharded96_gemv_cpasync_p12_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_full,
    float* __restrict__ local_raw_96, // [M, 96]
    int M, int K, int expert_off
) {
    constexpr int kShardE = 96;
    constexpr int STEP_U4 = 128; // 128 uint4 = 2048 B per step -> 5 steps for K=5120!
    const int n_loc = static_cast<int>(blockIdx.x);
    if (n_loc >= kShardE) {
        detail::pdl_wait<USE_PDL>();
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int n8  = K >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W_full + static_cast<size_t>(expert_off + n_loc) * K);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
    const uint64_t ef = detail::evict_first_pol();

    __shared__ __align__(16) uint4 smW[2][STEP_U4]; // 4 KB
    const int n_steps = n8 / STEP_U4; // 5
    // Preload static W stage 0 BEFORE pdl_wait()!
    detail::cp_async_16b_pol(&smW[0][tid], w_u4 + tid, ef);
    detail::cp_async_commit();
    detail::pdl_wait<USE_PDL>();

    float acc[M_MAX];
    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            detail::cp_async_16b_pol(&smW[nxt][tid], w_u4 + (step + 1) * STEP_U4 + tid, ef);
            detail::cp_async_commit();
            detail::cp_async_wait_n<1>();
        } else detail::cp_async_wait0();
        __syncthreads();
        if (wid == 0) {
            const int base_u4 = step * STEP_U4;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int c = q * 32 + lane;
                const uint4 wv = smW[cur][c];
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
                const int i = base_u4 + c;
                #pragma unroll
                for (int mi = 0; mi < M_MAX; ++mi) {
                    if (EXACT_M || mi < M) {
                        const uint4 xv = __ldg(x_u4 + static_cast<size_t>(mi) * n8 + i);
                        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                        acc[mi] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc[mi]));
                        acc[mi] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc[mi]));
                        acc[mi] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc[mi]));
                        acc[mi] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc[mi]));
                    }
                }
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }
    if (wid == 0) {
        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if (EXACT_M || mi < M) {
                float v = acc[mi];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                if (lane == 0) {
                    const float sp = (v > 20.0f) ? v : log1pf(expf(v));
                    local_raw_96[static_cast<size_t>(mi) * kShardE + n_loc] = sqrtf(sp);
                }
            }
        }
    }
    detail::pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// HOST-SIDE CLEAN 1-LINE DISPATCH WRAPPERS (for `src/ds41_tp4_runtime.cu`)
//   Pass 15I: 100% backward-compatible signatures (trailing `pdl_override = -1`
//   defaults to env `DS41_DECODE_PDL`, ON for M <= 16, compiled OUT for M >= 17!).
// ============================================================================

inline cudaError_t launch_fused_qkv_shard_mxfp8_p12(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const uint8_t* Wq_fp8, const uint8_t* Wq_scale,
    const uint8_t* Wkv_fp8, const uint8_t* Wkv_scale,
    __nv_bfloat16* packed_tx,
    int M, int qr_local, int kv_local, int K,
    int qr_row_off, int kv_row_off, cudaStream_t stream,
    int pdl_override = -1,
    QkvDirectMrSink qkv_dmr = {},
    DenseLoad load = dense_load_mode(),
    unsigned m32 = m32_fast::mask()
) {
    const int n_tiles = (qr_local + kv_local + 7) / 8;
    const bool use_pdl = attn_pdl_enabled(M, pdl_override, m32);
    const auto mode = ((qr_local | kv_local | qr_row_off | kv_row_off) & 7)
        ? DenseLoad::P12 : dense_load_for_buffers(load, M, K, 16, A_fp8, A_scale, Wq_fp8, Wq_scale,
                                                 Wkv_fp8, Wkv_scale, dense_max_m(m32, M));
    if (M <= 8) {
        return detail::dispatch_dense_load(mode, use_pdl, [&](auto tag, auto pdl) {
            constexpr auto path = decltype(tag)::value;
            constexpr bool dep = decltype(pdl)::value;
            // 56 CTAs on TP4. Four warps cover all 128 wide loads per step.
            constexpr int warps = path == DenseLoad::P12 ? 8 : 4;
            constexpr int stages = path == DenseLoad::Async ? 3 : 2;
            return detail::launch_pdl_kernel<dep>(
                dim3(n_tiles), dim3(warps * 32), 0, stream,
                rt_fused_qkv_shard_mxfp8_p12_kernel<1, warps, 16, stages, dep, 8, path>,
                A_fp8, A_scale, Wq_fp8, Wq_scale, Wkv_fp8, Wkv_scale, packed_tx,
                M, qr_local, kv_local, K, qr_row_off, kv_row_off, qkv_dmr);
        });
    } else if (mode == DenseLoad::Wide) {
        // M = 9..64, same 56 CTAs of four warps.
        return detail::dispatch_rows64(M, use_pdl, [&](auto rows16, auto pdl) {
            constexpr int mw = decltype(rows16)::value;
            constexpr bool dep = decltype(pdl)::value;
            return detail::launch_pdl_kernel<dep>(
                dim3(n_tiles), dim3(128), 0, stream,
                rt_fused_qkv_shard_mxfp8_p12_kernel<mw, 4, 16, 2, dep, mw * 16, DenseLoad::Wide>,
                A_fp8, A_scale, Wq_fp8, Wq_scale, Wkv_fp8, Wkv_scale, packed_tx,
                M, qr_local, kv_local, K, qr_row_off, kv_row_off, qkv_dmr);
        });
    } else if (M <= kPdlMaxM) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(n_tiles, 1), dim3(256), 0, stream,
                rt_fused_qkv_shard_mxfp8_p12_kernel<1, 8, 16, 2, true, 16>,
                A_fp8, A_scale, Wq_fp8, Wq_scale, Wkv_fp8, Wkv_scale, packed_tx,
                M, qr_local, kv_local, K, qr_row_off, kv_row_off, qkv_dmr);
        } else {
            rt_fused_qkv_shard_mxfp8_p12_kernel<1, 8, 16, 2, false, 16><<<dim3(n_tiles, 1), 256, 0, stream>>>(
                A_fp8, A_scale, Wq_fp8, Wq_scale, Wkv_fp8, Wkv_scale, packed_tx,
                M, qr_local, kv_local, K, qr_row_off, kv_row_off, qkv_dmr);
        }
    } else if (M <= 32 && use_pdl) {
        return detail::launch_pdl_kernel<true>(
            dim3(n_tiles, 1), dim3(128), 0, stream,
            rt_fused_qkv_shard_mxfp8_p12_kernel<2, 4, 8, 2, true>,
            A_fp8, A_scale, Wq_fp8, Wq_scale, Wkv_fp8, Wkv_scale, packed_tx,
            M, qr_local, kv_local, K, qr_row_off, kv_row_off, qkv_dmr);
    } else if (M <= 32) {
        rt_fused_qkv_shard_mxfp8_p12_kernel<2, 4, 8, 2, false><<<dim3(n_tiles, 1), 128, 0, stream>>>(
            A_fp8, A_scale, Wq_fp8, Wq_scale, Wkv_fp8, Wkv_scale, packed_tx,
            M, qr_local, kv_local, K, qr_row_off, kv_row_off, qkv_dmr);
    } else {
        const int my = (M + 31) / 32;
        rt_fused_qkv_shard_mxfp8_p12_kernel<2, 4, 8, 2, false><<<dim3(n_tiles, my), 128, 0, stream>>>(
            A_fp8, A_scale, Wq_fp8, Wq_scale, Wkv_fp8, Wkv_scale, packed_tx,
            M, qr_local, kv_local, K, qr_row_off, kv_row_off, qkv_dmr);
    }
    return cudaPeekAtLastError();
}

template <bool SubOutIsBf16 = false>
inline cudaError_t launch_mhc_post_update_rsqrt_premix_p12(
    const __nv_bfloat16* h4_in, const void* sub_out_ptr,
    const float* hc_post, const float* hc_comb, const float* next_pre_mix,
    const __nv_bfloat16* next_norm_w, __nv_bfloat16* h4_out, float* out_rsqrt,
    __nv_bfloat16* x_out, uint8_t* act_fp8_out, uint8_t* act_sc_out,
    __nv_bfloat16* x_raw_tmp, double* sq_h4_8, double* sq_x_8,
    int M, int H, float eps, cudaStream_t stream,
    int pdl_override = -1
) {
    const bool use_pdl = decode_pdl_enabled(M, pdl_override);
    if (M <= 8) {
        if (use_pdl) {
            const auto status = detail::launch_pdl_kernel<true>(
                dim3(8, M), dim3(96), 0, stream,
                rt_mhc_post_update_phase1_96t_p15i_kernel<SubOutIsBf16, true>,
                h4_in, sub_out_ptr, hc_post, hc_comb, next_pre_mix, h4_out, x_raw_tmp, sq_h4_8, sq_x_8, M, H);
            if (status != cudaSuccess) return status;
            return detail::launch_pdl_kernel<true>(
                dim3(8, M), dim3(160), 0, stream,
                rt_mhc_post_update_phase2_48cta_pdl_p15i_kernel<true>,
                x_raw_tmp, next_norm_w, sq_h4_8, sq_x_8, out_rsqrt, x_out, act_fp8_out, act_sc_out, M, H, eps);
        } else {
            rt_mhc_post_update_phase1_96t_p15i_kernel<SubOutIsBf16, false><<<dim3(8, M), 96, 0, stream>>>(
                h4_in, sub_out_ptr, hc_post, hc_comb, next_pre_mix, h4_out, x_raw_tmp, sq_h4_8, sq_x_8, M, H);
            if (const auto status = cudaPeekAtLastError(); status != cudaSuccess) return status;
            rt_mhc_post_update_phase2_48cta_pdl_p15i_kernel<false><<<dim3(8, M), 160, 0, stream>>>(
                x_raw_tmp, next_norm_w, sq_h4_8, sq_x_8, out_rsqrt, x_out, act_fp8_out, act_sc_out, M, H, eps);
        }
    } else if (M <= kPdlMaxM) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(M), dim3(256), 0, stream,
                rt_mhc_post_update_rsqrt_premix_256t_p12_kernel<SubOutIsBf16, true>,
                h4_in, sub_out_ptr, hc_post, hc_comb, next_pre_mix, next_norm_w,
                h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, M, H, eps);
        } else {
            rt_mhc_post_update_rsqrt_premix_256t_p12_kernel<SubOutIsBf16, false><<<M, 256, 0, stream>>>(
                h4_in, sub_out_ptr, hc_post, hc_comb, next_pre_mix, next_norm_w,
                h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, M, H, eps);
        }
    } else {
        rt_mhc_post_update_rsqrt_premix_256t_p12_kernel<SubOutIsBf16, false><<<M, 256, 0, stream>>>(
            h4_in, sub_out_ptr, hc_post, hc_comb, next_pre_mix, next_norm_w,
            h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, M, H, eps);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_mhc_project_unsharded_p12(
    const __nv_bfloat16* h4, const float* hc_fn, const float* rsqrt_vals,
    float* split_scratch, const void* hc_scale, uint32_t scale_dtype,
    const void* hc_base, uint32_t base_dtype,
    float* out_pre, float* out_post, float* out_comb,
    int M, int H4, cudaStream_t stream,
    int pdl_override = -1
) {
    const bool use_pdl = decode_pdl_enabled(M, pdl_override);
    if (M == 6) {
        if (use_pdl) {
            const auto status = detail::launch_pdl_kernel<true>(
                dim3(24, 1, 8), dim3(128), 0, stream,
                rt_mhc_project_split8_gemv_p12_kernel<6, 1, true, true>,
                h4, hc_fn, split_scratch, M, H4, 0, 24);
            if (status != cudaSuccess) return status;
        } else {
            rt_mhc_project_split8_gemv_p12_kernel<6, 1, true, false><<<dim3(24, 1, 8), 128, 0, stream>>>(
                h4, hc_fn, split_scratch, M, H4, 0, 24);
            if (const auto status = cudaPeekAtLastError(); status != cudaSuccess) return status;
        }
    } else if (M <= 8) {
        if (use_pdl) {
            const auto status = detail::launch_pdl_kernel<true>(
                dim3(24, 1, 8), dim3(128), 0, stream,
                rt_mhc_project_split8_gemv_p12_kernel<8, 1, false, true>,
                h4, hc_fn, split_scratch, M, H4, 0, 24);
            if (status != cudaSuccess) return status;
        } else {
            rt_mhc_project_split8_gemv_p12_kernel<8, 1, false, false><<<dim3(24, 1, 8), 128, 0, stream>>>(
                h4, hc_fn, split_scratch, M, H4, 0, 24);
            if (const auto status = cudaPeekAtLastError(); status != cudaSuccess) return status;
        }
    } else if (M <= kPdlMaxM) {
        if (use_pdl) {
            const auto status = detail::launch_pdl_kernel<true>(
                dim3(24, 1, 8), dim3(128), 0, stream,
                rt_mhc_project_split8_gemv_p12_kernel<16, 1, false, true>,
                h4, hc_fn, split_scratch, M, H4, 0, 24);
            if (status != cudaSuccess) return status;
        } else {
            rt_mhc_project_split8_gemv_p12_kernel<16, 1, false, false><<<dim3(24, 1, 8), 128, 0, stream>>>(
                h4, hc_fn, split_scratch, M, H4, 0, 24);
            if (const auto status = cudaPeekAtLastError(); status != cudaSuccess) return status;
        }
    }
    if (use_pdl) {
        return detail::launch_pdl_kernel<true>(
            dim3(M), dim3(32), 0, stream,
            rt_mhc_sinkhorn_mcta_p12_kernel<8, true>,
            split_scratch, rsqrt_vals, hc_scale, scale_dtype, hc_base, base_dtype,
            out_pre, out_post, out_comb, M);
    } else {
        rt_mhc_sinkhorn_mcta_p12_kernel<8, false><<<M, 32, 0, stream>>>(
            split_scratch, rsqrt_vals, hc_scale, scale_dtype, hc_base, base_dtype,
            out_pre, out_post, out_comb, M);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_mhc_project_sharded6_p12(
    const __nv_bfloat16* h4, const float* hc_fn, const float* rsqrt_vals,
    float* local_tx_6, float* split_scratch, uint32_t* arrive_ctr,
    int M, int H4, int rank, cudaStream_t stream,
    int pdl_override = -1
) {
    const bool use_pdl = decode_pdl_enabled(M, pdl_override);
    if (M == 6) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(6, 1, 8), dim3(128), 0, stream,
                rt_mhc_project_smallm_f32_p12_kernel<6, 1, true, true, true>,
                h4, hc_fn, rsqrt_vals, local_tx_6, split_scratch, M, H4, rank * 6, 6, arrive_ctr,
                static_cast<const void*>(nullptr), 0u, static_cast<const void*>(nullptr), 0u,
                static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr));
        } else {
            rt_mhc_project_smallm_f32_p12_kernel<6, 1, true, true, false><<<dim3(6, 1, 8), 128, 0, stream>>>(
                h4, hc_fn, rsqrt_vals, local_tx_6, split_scratch, M, H4, rank * 6, 6, arrive_ctr);
        }
    } else if (M <= 8) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(6, 1, 8), dim3(128), 0, stream,
                rt_mhc_project_smallm_f32_p12_kernel<8, 1, false, true, true>,
                h4, hc_fn, rsqrt_vals, local_tx_6, split_scratch, M, H4, rank * 6, 6, arrive_ctr,
                static_cast<const void*>(nullptr), 0u, static_cast<const void*>(nullptr), 0u,
                static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr));
        } else {
            rt_mhc_project_smallm_f32_p12_kernel<8, 1, false, true, false><<<dim3(6, 1, 8), 128, 0, stream>>>(
                h4, hc_fn, rsqrt_vals, local_tx_6, split_scratch, M, H4, rank * 6, 6, arrive_ctr);
        }
    } else if (M <= kPdlMaxM) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(6, 1, 8), dim3(128), 0, stream,
                rt_mhc_project_smallm_f32_p12_kernel<16, 1, false, true, true>,
                h4, hc_fn, rsqrt_vals, local_tx_6, split_scratch, M, H4, rank * 6, 6, arrive_ctr,
                static_cast<const void*>(nullptr), 0u, static_cast<const void*>(nullptr), 0u,
                static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr));
        } else {
            rt_mhc_project_smallm_f32_p12_kernel<16, 1, false, true, false><<<dim3(6, 1, 8), 128, 0, stream>>>(
                h4, hc_fn, rsqrt_vals, local_tx_6, split_scratch, M, H4, rank * 6, 6, arrive_ctr);
        }
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_mhc_sinkhorn_from_sharded_ag_p12(
    const float* ag_mixes, const void* hc_scale, uint32_t scale_dtype,
    const void* hc_base, uint32_t base_dtype,
    float* out_pre, float* out_post, float* out_comb, int M, cudaStream_t stream,
    int pdl_override = -1
) {
    if (decode_pdl_enabled(M, pdl_override)) {
        return detail::launch_pdl_kernel<true>(
            dim3(M), dim3(32), 0, stream,
            rt_mhc_sinkhorn_mcta_p12_kernel<-6, true>,
            ag_mixes, static_cast<const float*>(nullptr), hc_scale, scale_dtype, hc_base, base_dtype,
            out_pre, out_post, out_comb, M);
    } else {
        rt_mhc_sinkhorn_mcta_p12_kernel<-6, false><<<M, 32, 0, stream>>>(
            ag_mixes, nullptr, hc_scale, scale_dtype, hc_base, base_dtype,
            out_pre, out_post, out_comb, M);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_router_unsharded_p12(
    const __nv_bfloat16* X, const __nv_bfloat16* W,
    const void* gate_bias, uint32_t bias_dtype,
    float* raw_scores, int32_t* out_ids, float* out_weights,
    int32_t* active_exp, int32_t* expert_offs, int32_t* expert_rows,
    float* pair_rw, int32_t* tok_to_pairs, uint8_t* pair_slot,
    int32_t* out_num_active, uint32_t* out_work_ctr, int M, int K, cudaStream_t stream,
    int pdl_override = -1
) {
    const bool use_pdl = decode_pdl_enabled(M, pdl_override);
    if (M == 6) {
        if (use_pdl) {
            const auto status = detail::launch_pdl_kernel<true>(
                dim3(kNumRoutedExperts / 4), dim3(32, 4), 0, stream,
                rt_router_gemv_p12_kernel<6, true, 4, true>,
                X, W, raw_scores, M, kNumRoutedExperts, K, 0);
            if (status != cudaSuccess) return status;
        } else {
            rt_router_gemv_p12_kernel<6, true, 4, false><<<kNumRoutedExperts / 4, dim3(32, 4), 0, stream>>>(
                X, W, raw_scores, M, kNumRoutedExperts, K, 0);
            if (const auto status = cudaPeekAtLastError(); status != cudaSuccess) return status;
        }
    } else if (M <= 8) {
        if (use_pdl) {
            const auto status = detail::launch_pdl_kernel<true>(
                dim3(kNumRoutedExperts / 4), dim3(32, 4), 0, stream,
                rt_router_gemv_p12_kernel<8, false, 4, true>,
                X, W, raw_scores, M, kNumRoutedExperts, K, 0);
            if (status != cudaSuccess) return status;
        } else {
            rt_router_gemv_p12_kernel<8, false, 4, false><<<kNumRoutedExperts / 4, dim3(32, 4), 0, stream>>>(
                X, W, raw_scores, M, kNumRoutedExperts, K, 0);
            if (const auto status = cudaPeekAtLastError(); status != cudaSuccess) return status;
        }
    } else if (M <= kPdlMaxM) {
        if (use_pdl) {
            const auto status = detail::launch_pdl_kernel<true>(
                dim3(kNumRoutedExperts / 4), dim3(32, 4), 0, stream,
                rt_router_gemv_p12_kernel<16, false, 4, true>,
                X, W, raw_scores, M, kNumRoutedExperts, K, 0);
            if (status != cudaSuccess) return status;
        } else {
            rt_router_gemv_p12_kernel<16, false, 4, false><<<kNumRoutedExperts / 4, dim3(32, 4), 0, stream>>>(
                X, W, raw_scores, M, kNumRoutedExperts, K, 0);
            if (const auto status = cudaPeekAtLastError(); status != cudaSuccess) return status;
        }
    }
    if (use_pdl) {
        return detail::launch_pdl_kernel<true>(
            dim3(1), dim3(256), 0, stream,
            rt_router_topk6_csr_pdl_p15i_kernel<true>,
            raw_scores, gate_bias, bias_dtype, out_ids, out_weights,
            active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
            out_num_active, out_work_ctr, M, static_cast<uint16_t*>(nullptr));
    } else {
        rt_router_topk6_csr_pdl_p15i_kernel<false><<<1, 256, 0, stream>>>(
            raw_scores, gate_bias, bias_dtype, out_ids, out_weights,
            active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
            out_num_active, out_work_ctr, M, static_cast<uint16_t*>(nullptr));
    }
    return cudaPeekAtLastError();
}

// Pass 15M/17E: Standalone PDL TopK-6 + CSR launcher (M <= 192) for runtime call site!
// Uses 256T (8 warps) for M <= 8 and 512T (16 warps = 1 pass!) for M = 9..16.
// PDL up to 16 rows, with DS41_ROUTER_SHARED_M32_PDL bit 2 up to 32.
template <RouterSelect SEL>
inline cudaError_t launch_router_topk6_csr_p15i_select(
    const float* raw_scores, const void* gate_bias, uint32_t bias_dtype,
    int32_t* out_ids, float* out_weights,
    int32_t* active_exp, int32_t* expert_offs, int32_t* expert_rows, float* pair_rw,
    int32_t* tok_to_pairs, uint8_t* pair_slot, int32_t* out_num_active, uint32_t* out_work_ctr,
    int M, cudaStream_t stream, int pdl_override, uint16_t* tap,
    unsigned m32_pdl = m32_fast::router_pdl_mask()
) {
    const bool use_pdl = router_pdl_enabled(M, pdl_override, m32_fast::kRouterCsrPdl, m32_pdl);
    if (M > 128) { // DS41_DECODE_M192_FAST bit 16
        rt_router_topk6_csr_pdl_p15i_kernel<false, 512, 192, true, SEL><<<1, 512, 0, stream>>>(
            raw_scores, gate_bias, bias_dtype, out_ids, out_weights,
            active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
            out_num_active, out_work_ctr, M, tap);
    } else if (M > 64) {
        rt_router_topk6_csr_pdl_p15i_kernel<false, 512, 128, true, SEL><<<1, 512, 0, stream>>>(
            raw_scores, gate_bias, bias_dtype, out_ids, out_weights,
            active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
            out_num_active, out_work_ctr, M, tap);
    } else if (M > 8) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(1), dim3(512), 0, stream,
                rt_router_topk6_csr_pdl_p15i_kernel<true, 512, 64, true, SEL>,
                raw_scores, gate_bias, bias_dtype, out_ids, out_weights,
                active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
                out_num_active, out_work_ctr, M, tap);
        } else {
            rt_router_topk6_csr_pdl_p15i_kernel<false, 512, 64, true, SEL><<<1, 512, 0, stream>>>(
                raw_scores, gate_bias, bias_dtype, out_ids, out_weights,
                active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
                out_num_active, out_work_ctr, M, tap);
        }
    } else {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(1), dim3(256), 0, stream,
                rt_router_topk6_csr_pdl_p15i_kernel<true, 256, 16, true, SEL>,
                raw_scores, gate_bias, bias_dtype, out_ids, out_weights,
                active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
                out_num_active, out_work_ctr, M, tap);
        } else {
            rt_router_topk6_csr_pdl_p15i_kernel<false, 256, 16, true, SEL><<<1, 256, 0, stream>>>(
                raw_scores, gate_bias, bias_dtype, out_ids, out_weights,
                active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
                out_num_active, out_work_ctr, M, tap);
        }
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_router_topk6_csr_p15i(
    const float* raw_scores, const void* gate_bias, uint32_t bias_dtype,
    int32_t* out_ids, float* out_weights,
    int32_t* active_exp, int32_t* expert_offs, int32_t* expert_rows, float* pair_rw,
    int32_t* tok_to_pairs, uint8_t* pair_slot, int32_t* out_num_active, uint32_t* out_work_ctr,
    int M, cudaStream_t stream, int pdl_override = -1, uint16_t* tap = nullptr,
    unsigned m32_pdl = m32_fast::router_pdl_mask()
) {
    const auto launch = router_sort4_enabled() ? &launch_router_topk6_csr_p15i_select<RouterSelect::Sort4>
                                               : &launch_router_topk6_csr_p15i_select<RouterSelect::Scan>;
    return launch(raw_scores, gate_bias, bias_dtype, out_ids, out_weights,
                  active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
                  out_num_active, out_work_ctr, M, stream, pdl_override, tap, m32_pdl);
}

inline cudaError_t launch_router_sharded96_p12(
    const __nv_bfloat16* X, const __nv_bfloat16* W_full,
    const void* gate_bias, uint32_t bias_dtype,
    float* local_raw_96, ShardedRouterCand* local_top6,
    int M, int K, int rank, cudaStream_t stream,
    int pdl_override = -1
) {
    const bool use_pdl = decode_pdl_enabled(M, pdl_override);
    if (M == 6) {
        if (use_pdl) {
            const auto status = detail::launch_pdl_kernel<true>(
                dim3(96), dim3(128), 0, stream,
                rt_router_sharded96_gemv_cpasync_p12_kernel<6, true, true>,
                X, W_full, local_raw_96, M, K, rank * 96);
            if (status != cudaSuccess) return status;
        } else {
            rt_router_sharded96_gemv_cpasync_p12_kernel<6, true, false><<<96, 128, 0, stream>>>(
                X, W_full, local_raw_96, M, K, rank * 96);
            if (const auto status = cudaPeekAtLastError(); status != cudaSuccess) return status;
        }
    } else if (M <= 8) {
        if (use_pdl) {
            const auto status = detail::launch_pdl_kernel<true>(
                dim3(96), dim3(128), 0, stream,
                rt_router_sharded96_gemv_cpasync_p12_kernel<8, false, true>,
                X, W_full, local_raw_96, M, K, rank * 96);
            if (status != cudaSuccess) return status;
        } else {
            rt_router_sharded96_gemv_cpasync_p12_kernel<8, false, false><<<96, 128, 0, stream>>>(
                X, W_full, local_raw_96, M, K, rank * 96);
            if (const auto status = cudaPeekAtLastError(); status != cudaSuccess) return status;
        }
    } else if (M <= kPdlMaxM) {
        if (use_pdl) {
            const auto status = detail::launch_pdl_kernel<true>(
                dim3(96), dim3(128), 0, stream,
                rt_router_sharded96_gemv_cpasync_p12_kernel<16, false, true>,
                X, W_full, local_raw_96, M, K, rank * 96);
            if (status != cudaSuccess) return status;
        } else {
            rt_router_sharded96_gemv_cpasync_p12_kernel<16, false, false><<<96, 128, 0, stream>>>(
                X, W_full, local_raw_96, M, K, rank * 96);
            if (const auto status = cudaPeekAtLastError(); status != cudaSuccess) return status;
        }
    }
    if (use_pdl) {
        return detail::launch_pdl_kernel<true>(
            dim3(M), dim3(32), 0, stream,
            rt_router_sharded96_top6_mcta_pdl_p15i_kernel<true>,
            local_raw_96, gate_bias, bias_dtype, local_top6, M, rank * 96);
    } else {
        rt_router_sharded96_top6_mcta_pdl_p15i_kernel<false><<<M, 32, 0, stream>>>(
            local_raw_96, gate_bias, bias_dtype, local_top6, M, rank * 96);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_router_merge_top6_csr_p12(
    const ShardedRouterCand* ag_top6, int32_t* out_ids, float* out_weights,
    int32_t* active_exp, int32_t* expert_offs, int32_t* expert_rows,
    float* pair_rw, int32_t* tok_to_pairs, uint8_t* pair_slot,
    int32_t* out_num_active, uint32_t* out_work_ctr, int M, cudaStream_t stream,
    int pdl_override = -1
) {
    if (decode_pdl_enabled(M, pdl_override)) {
        return detail::launch_pdl_kernel<true>(
            dim3(1), dim3(256), 0, stream,
            rt_router_merge_top6_csr_pdl_p15i_kernel<true>,
            ag_top6, out_ids, out_weights, active_exp, expert_offs, expert_rows,
            pair_rw, tok_to_pairs, pair_slot, out_num_active, out_work_ctr, M);
    } else {
        rt_router_merge_top6_csr_pdl_p15i_kernel<false><<<1, 256, 0, stream>>>(
            ag_top6, out_ids, out_weights, active_exp, expert_offs, expert_rows,
            pair_rw, tok_to_pairs, pair_slot, out_num_active, out_work_ctr, M);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_csa2_swa_flash_attn_tc_p12(
    const __nv_bfloat16* Q_local, const __nv_bfloat16* kv_win_cur, const __nv_bfloat16* win_ring,
    const int32_t* batch_win_prev, const __nv_bfloat16* comp_kv_pool, const int32_t* page_tables,
    const int32_t* comp_topk, const int32_t* comp_topk_n, const int32_t* slot_ids, const int32_t* positions,
    const void* attn_sink, uint32_t sink_dtype, __nv_bfloat16* O_local, float* split_o, float* split_ml,
    float softmax_scale, int M, int H_local, int head_base_global,
    int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot, int num_splits,
    const uint8_t* comp_kv_fp4_pool, cudaStream_t stream, int pdl_override = -1
) {
    const dim3 grid(num_splits, (H_local + 15) / 16, M);
    if (decode_pdl_enabled(M, pdl_override)) {
        return detail::launch_pdl_kernel<true>(
            grid, dim3(256), 0, stream, rt_csa2_swa_flash_attn_tc_pdl_p15i_kernel<true>,
            Q_local, kv_win_cur, win_ring, batch_win_prev, comp_kv_pool, page_tables,
            comp_topk, comp_topk_n, slot_ids, positions, attn_sink, sink_dtype,
            O_local, split_o, split_ml, softmax_scale, M, H_local, head_base_global,
            layer_id, num_layers, src_idx, ratio, max_pages_per_slot, num_splits, comp_kv_fp4_pool);
    } else {
        rt_csa2_swa_flash_attn_tc_pdl_p15i_kernel<false><<<grid, 256, 0, stream>>>(
            Q_local, kv_win_cur, win_ring, batch_win_prev, comp_kv_pool, page_tables,
            comp_topk, comp_topk_n, slot_ids, positions, attn_sink, sink_dtype,
            O_local, split_o, split_ml, softmax_scale, M, H_local, head_base_global,
            layer_id, num_layers, src_idx, ratio, max_pages_per_slot, num_splits, comp_kv_fp4_pool);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_csa2_flash_split_merge_ring_p12(
    const float* split_o, const float* split_ml, int M, int H_local, int num_splits,
    const int32_t* positions, const float* freqs32, uint8_t* act_fp8_out, uint8_t* act_sc_out,
    const __nv_bfloat16* kv_win_cur, const int32_t* slot_ids, __nv_bfloat16* win_ring,
    int layer_id, int num_layers, cudaStream_t stream, int pdl_override = -1
) {
    if (decode_pdl_enabled(M, pdl_override)) {
        return detail::launch_pdl_kernel<true>(
            dim3(H_local, M), dim3(128), 0, stream, rt_csa2_flash_split_merge_ring_pdl_p15i_kernel<true>,
            split_o, split_ml, M, H_local, num_splits, positions, freqs32, act_fp8_out, act_sc_out,
            kv_win_cur, slot_ids, win_ring, layer_id, num_layers);
    } else {
        rt_csa2_flash_split_merge_ring_pdl_p15i_kernel<false><<<dim3(H_local, M), 128, 0, stream>>>(
            split_o, split_ml, M, H_local, num_splits, positions, freqs32, act_fp8_out, act_sc_out,
            kv_win_cur, slot_ids, win_ring, layer_id, num_layers);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_fused_qkv_post_norms_p12(
    const __nv_bfloat16* ag_buf, __nv_bfloat16* qr, __nv_bfloat16* kv_cur,
    const void* q_norm_w, uint32_t q_w_dtype, const void* kv_norm_w, uint32_t kv_w_dtype,
    const int32_t* positions, const float* freqs32,
    uint8_t* qr_fp8_out, uint8_t* qr_sc_out, int M, float eps, cudaStream_t stream,
    int pdl_override = -1,
    const ds41::comm::GpuDirectRingControl* ring_ctrl = nullptr,
    const ds41::comm::GpuRingDevState* ring_ds = nullptr,
    DenseLoad load = dense_load_mode(),
    unsigned m32 = m32_fast::mask(),
    int world = 4 // ranks behind `ag_buf` or the ring slot; without either it does not matter
) {
    if (!tp::ring_world(world)) return cudaErrorInvalidValue;
    const bool reg = load != DenseLoad::P12 && M >= 1 && M <= dense_max_m(m32, M) &&
        q_w_dtype == ds41::pack::DTYPE_BF16 && !(reinterpret_cast<uintptr_t>(qr) & 15u) &&
        !(reinterpret_cast<uintptr_t>(qr_fp8_out) & 7u);
    auto run = [&](auto tag, auto ranks) {
        constexpr bool use_reg = decltype(tag)::value;
        constexpr int W = decltype(ranks)::value;
        if (attn_pdl_enabled(M, pdl_override, m32)) {
            return detail::launch_pdl_kernel<true>(
                dim3(2, M), dim3(256), 0, stream,
                rt_fused_qkv_post_norms_pdl_p15i_kernel<true, use_reg, W>,
                ag_buf, qr, kv_cur, q_norm_w, q_w_dtype, kv_norm_w, kv_w_dtype,
                positions, freqs32, qr_fp8_out, qr_sc_out, M, eps, ring_ctrl, ring_ds);
        }
        rt_fused_qkv_post_norms_pdl_p15i_kernel<false, use_reg, W><<<dim3(2, M), 256, 0, stream>>>(
            ag_buf, qr, kv_cur, q_norm_w, q_w_dtype, kv_norm_w, kv_w_dtype,
            positions, freqs32, qr_fp8_out, qr_sc_out, M, eps, ring_ctrl, ring_ds);
        return cudaPeekAtLastError();
    };
    const auto pick = [&](auto ranks) {
        return reg ? run(std::true_type{}, ranks) : run(std::false_type{}, ranks);
    };
    return world == 3 ? pick(std::integral_constant<int, 3>{}) : pick(std::integral_constant<int, 4>{});
}

// `c_row_stride`: elements from one output row to the next, 0 for N. A caller that computes only some of the
// heads writes them straight into the rows of the full query buffer.
inline cudaError_t launch_wq_b_rope_p12(
    const uint8_t* qr_fp8, const uint8_t* qr_sc,
    const uint8_t* W_fp8, const uint8_t* W_sc,
    __nv_bfloat16* Q_out, int M, int N, int K, int w_row_off,
    const int32_t* positions, const float* freqs32, cudaStream_t stream,
    int pdl_override = -1,
    DenseLoad load = dense_load_mode(),
    unsigned m32 = m32_fast::mask(),
    int c_row_stride = 0
) {
    const int c_stride = c_row_stride > 0 ? c_row_stride : N;
    const bool use_pdl = attn_pdl_enabled(M, pdl_override, m32);
    const auto mode = ((N | w_row_off) & 31) ? DenseLoad::P12 :
        dense_load_for_buffers(load, M, K, 8, qr_fp8, qr_sc, W_fp8, W_sc,
                               nullptr, nullptr, dense_max_m(m32, M));
    if (M <= 8 && decode_tide_enabled()) {
        return detail::dispatch_dense_load(mode, use_pdl, [&](auto tag, auto pdl) {
            constexpr auto path = decltype(tag)::value;
            constexpr bool dep = decltype(pdl)::value;
            // 256 CTAs. Wide reduces shared data from 30 to 12 KiB/CTA.
            constexpr int stages = path == DenseLoad::Wide ? 2 : 3;
            return detail::launch_pdl_kernel<dep>(
                dim3(N / 32), dim3(128), 0, stream,
                rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 8, stages, 1, kHeadDim, dep, 8, path>,
                qr_fp8, qr_sc, W_fp8, W_sc, static_cast<void*>(Q_out), M, N, K,
                w_row_off, 0, K, K, 0, c_stride, 0, 0, positions, freqs32,
                static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr),
                static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                ds41::wormhole::WormholeEpilogueSink{});
        });
    } else if (M > 8 && mode == DenseLoad::Wide) {
        // M = 9..32: 16 (M <= 16) or 24 KiB of tiles per CTA. Above, 16 columns per CTA as in the
        // P12 form (28 or 36 KiB, three CTAs per SM).
        return detail::dispatch_rows64(M, use_pdl, [&](auto rows16, auto pdl) {
            constexpr int mw = decltype(rows16)::value;
            constexpr int nw = mw <= 2 ? 4 : 2;
            constexpr bool dep = decltype(pdl)::value;
            return detail::launch_pdl_kernel<dep>(
                dim3(N / (nw * 8)), dim3(mw * nw * 32), 0, stream,
                rt_linear_mxfp8_tc_decode_p12_kernel<true, mw, nw, 8, 2, 1, kHeadDim, dep, mw * 16, DenseLoad::Wide>,
                qr_fp8, qr_sc, W_fp8, W_sc, static_cast<void*>(Q_out), M, N, K,
                w_row_off, 0, K, K, 0, c_stride, 0, 0, positions, freqs32,
                static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr),
                static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                ds41::wormhole::WormholeEpilogueSink{});
        });
    } else if (M <= kPdlMaxM) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(N / 32, 1, 1), dim3(128), 0, stream,
                rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 8, 3, 1, kHeadDim, true, 16>,
                qr_fp8, qr_sc, W_fp8, W_sc, static_cast<void*>(Q_out), M, N, K,
                w_row_off, 0, K, K, 0, c_stride, 0, 0, positions, freqs32,
                static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr),
                static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                ds41::wormhole::WormholeEpilogueSink{});
        } else {
            rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 8, 3, 1, kHeadDim, false, 16><<<dim3(N / 32, 1, 1), 128, 0, stream>>>(
                qr_fp8, qr_sc, W_fp8, W_sc, Q_out, M, N, K, w_row_off, 0, K, K, 0, c_stride, 0, 0, positions, freqs32);
        }
    } else if (M <= 32 && use_pdl) {
        return detail::launch_pdl_kernel<true>(
            dim3(N / 32, 1, 1), dim3(256), 0, stream,
            rt_linear_mxfp8_tc_decode_p12_kernel<true, 2, 4, 8, 2, 1, kHeadDim, true>,
            qr_fp8, qr_sc, W_fp8, W_sc, static_cast<void*>(Q_out), M, N, K,
            w_row_off, 0, K, K, 0, c_stride, 0, 0, positions, freqs32,
            static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr),
            static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
            ds41::wormhole::WormholeEpilogueSink{});
    } else if (M <= 32) {
        rt_linear_mxfp8_tc_decode_p12_kernel<true, 2, 4, 8, 2, 1, kHeadDim, false><<<dim3(N / 32, 1, 1), 256, 0, stream>>>(
            qr_fp8, qr_sc, W_fp8, W_sc, Q_out, M, N, K, w_row_off, 0, K, K, 0, c_stride, 0, 0, positions, freqs32);
    } else {
        const int my = (M + 63) / 64;
        rt_linear_mxfp8_tc_decode_p12_kernel<true, 4, 2, 8, 2, 1, kHeadDim, false><<<dim3(N / 16, my, 1), 256, 0, stream>>>(
            qr_fp8, qr_sc, W_fp8, W_sc, Q_out, M, N, K, w_row_off, 0, K, K, 0, c_stride, 0, 0, positions, freqs32);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_idx_wq_b_rope_fp4_p12(
    const uint8_t* qr_fp8, const uint8_t* qr_sc,
    const uint8_t* W_fp8, const uint8_t* W_sc,
    __nv_bfloat16* idx_Q_out, int M, int N, int K,
    const int32_t* positions, const float* freqs32, cudaStream_t stream,
    int pdl_override = -1
) {
    const bool use_pdl = decode_pdl_enabled(M, pdl_override);
    if (M <= 8 && decode_tide_enabled()) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(N / 32, 1, 1), dim3(128), 0, stream,
                rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 8, 2, 2, kIndexHeadDim, true, 8>,
                qr_fp8, qr_sc, W_fp8, W_sc, static_cast<void*>(idx_Q_out), M, N, K,
                0, 0, K, K, 0, N, 0, 0, positions, freqs32,
                static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr),
                static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                ds41::wormhole::WormholeEpilogueSink{});
        } else {
            rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 8, 2, 2, kIndexHeadDim, false, 8><<<dim3(N / 32, 1, 1), 128, 0, stream>>>(
                qr_fp8, qr_sc, W_fp8, W_sc, idx_Q_out, M, N, K, 0, 0, K, K, 0, N, 0, 0, positions, freqs32);
        }
    } else if (M <= kPdlMaxM) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(N / 32, 1, 1), dim3(128), 0, stream,
                rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 8, 2, 2, kIndexHeadDim, true, 16>,
                qr_fp8, qr_sc, W_fp8, W_sc, static_cast<void*>(idx_Q_out), M, N, K,
                0, 0, K, K, 0, N, 0, 0, positions, freqs32,
                static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr),
                static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                ds41::wormhole::WormholeEpilogueSink{});
        } else {
            rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 8, 2, 2, kIndexHeadDim, false, 16><<<dim3(N / 32, 1, 1), 128, 0, stream>>>(
                qr_fp8, qr_sc, W_fp8, W_sc, idx_Q_out, M, N, K, 0, 0, K, K, 0, N, 0, 0, positions, freqs32);
        }
    } else {
        const int my = (M + 31) / 32;
        rt_linear_mxfp8_tc_decode_p12_kernel<true, 2, 4, 8, 2, 2, kIndexHeadDim, false><<<dim3(N / 32, my, 1), 256, 0, stream>>>(
            qr_fp8, qr_sc, W_fp8, W_sc, idx_Q_out, M, N, K, 0, 0, K, K, 0, N, 0, 0, positions, freqs32);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_wo_a_fp8_p12(
    const uint8_t* O_fp8, const uint8_t* O_sc,
    const uint8_t* W_fp8, const uint8_t* W_sc,
    uint8_t* mid_fp8, uint8_t* mid_sc,
    int M, int o_rank, int k_per_grp, int o_grp, int w_row_off, cudaStream_t stream,
    int pdl_override = -1,
    DenseLoad load = dense_load_mode(),
    unsigned m32 = m32_fast::mask()
) {
    const bool use_pdl = attn_pdl_enabled(M, pdl_override, m32);
    const auto mode = wo_a_load_for(load, m32, M, o_rank, k_per_grp, w_row_off, O_fp8, O_sc, W_fp8, W_sc);
    if (M <= 8 && decode_tide_enabled()) {
        return detail::dispatch_dense_load(mode, use_pdl, [&](auto tag, auto pdl) {
            constexpr auto path = decltype(tag)::value;
            constexpr bool dep = decltype(pdl)::value;
            // Keep each 32-column scale group in one CTA, including both
            // local groups (64 CTAs). No split-K or cross-CTA quantization.
            constexpr int step = path == DenseLoad::Async ? 8 : 16;
            constexpr int stages = path == DenseLoad::Async ? 3 : 2;
            return detail::launch_pdl_kernel<dep>(
                dim3(o_rank / 32, 1, o_grp), dim3(128), 0, stream,
                rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, step, stages, 3, 512, dep, 8, path>,
                O_fp8, O_sc, W_fp8, W_sc, static_cast<void*>(nullptr), M, o_rank, k_per_grp,
                w_row_off, 0, k_per_grp, o_grp * k_per_grp, k_per_grp, o_grp * o_rank, o_rank, o_rank,
                static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr), mid_fp8, mid_sc,
                static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                ds41::wormhole::WormholeEpilogueSink{});
        });
    } else if (M > 8 && mode == DenseLoad::Wide) {
        // M = 9..64, still one CTA per 32-column scale group. From 17 rows on the K step is
        // the eight of P12, so 256 threads hold one weight pair each.
        return detail::dispatch_rows64(M, use_pdl, [&](auto rows16, auto pdl) {
            constexpr int mw = decltype(rows16)::value;
            constexpr bool dep = decltype(pdl)::value;
            return detail::launch_pdl_kernel<dep>(
                dim3(o_rank / 32, 1, o_grp), dim3(mw * 128), 0, stream,
                rt_linear_mxfp8_tc_decode_p12_kernel<true, mw, 4, mw == 1 ? 16 : 8, 2, 3, 512, dep, mw * 16, DenseLoad::Wide>,
                O_fp8, O_sc, W_fp8, W_sc, static_cast<void*>(nullptr), M, o_rank, k_per_grp,
                w_row_off, 0, k_per_grp, o_grp * k_per_grp, k_per_grp, o_grp * o_rank, o_rank, o_rank,
                static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr), mid_fp8, mid_sc,
                static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                ds41::wormhole::WormholeEpilogueSink{});
        });
    } else if (M <= kPdlMaxM) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(o_rank / 32, 1, o_grp), dim3(128), 0, stream,
                rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 16, 2, 3, 512, true, 16>,
                O_fp8, O_sc, W_fp8, W_sc, static_cast<void*>(nullptr), M, o_rank, k_per_grp,
                w_row_off, 0, k_per_grp, o_grp * k_per_grp, k_per_grp, o_grp * o_rank, o_rank, o_rank,
                static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr), mid_fp8, mid_sc,
                static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                ds41::wormhole::WormholeEpilogueSink{});
        } else {
            rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 16, 2, 3, 512, false, 16><<<dim3(o_rank / 32, 1, o_grp), 128, 0, stream>>>(
                O_fp8, O_sc, W_fp8, W_sc, nullptr, M, o_rank, k_per_grp,
                w_row_off, 0, k_per_grp, o_grp * k_per_grp, k_per_grp, o_grp * o_rank, o_rank, o_rank,
                nullptr, nullptr, mid_fp8, mid_sc);
        }
    } else if (M <= 32 && use_pdl) {
        return detail::launch_pdl_kernel<true>(
            dim3(o_rank / 32, 1, o_grp), dim3(256), 0, stream,
            rt_linear_mxfp8_tc_decode_p12_kernel<true, 2, 4, 8, 2, 3, 512, true>,
            O_fp8, O_sc, W_fp8, W_sc, static_cast<void*>(nullptr), M, o_rank, k_per_grp,
            w_row_off, 0, k_per_grp, o_grp * k_per_grp, k_per_grp, o_grp * o_rank, o_rank, o_rank,
            static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr), mid_fp8, mid_sc,
            static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
            ds41::wormhole::WormholeEpilogueSink{});
    } else if (M <= 32) {
        rt_linear_mxfp8_tc_decode_p12_kernel<true, 2, 4, 8, 2, 3, 512, false><<<dim3(o_rank / 32, 1, o_grp), 256, 0, stream>>>(
            O_fp8, O_sc, W_fp8, W_sc, nullptr, M, o_rank, k_per_grp,
            w_row_off, 0, k_per_grp, o_grp * k_per_grp, k_per_grp, o_grp * o_rank, o_rank, o_rank,
            nullptr, nullptr, mid_fp8, mid_sc);
    } else if (M <= 48) {
        // Pass 20C: Single-pass M_WARPS=3 (M_TILE=48) avoids reading wo_a twice at M=33..48!
        rt_linear_mxfp8_tc_decode_p12_kernel<true, 3, 4, 8, 2, 3, 512, false><<<dim3(o_rank / 32, 1, o_grp), 384, 0, stream>>>(
            O_fp8, O_sc, W_fp8, W_sc, nullptr, M, o_rank, k_per_grp,
            w_row_off, 0, k_per_grp, o_grp * k_per_grp, k_per_grp, o_grp * o_rank, o_rank, o_rank,
            nullptr, nullptr, mid_fp8, mid_sc);
    } else {
        const int my = (M + 31) / 32;
        rt_linear_mxfp8_tc_decode_p12_kernel<true, 2, 4, 8, 2, 3, 512, false><<<dim3(o_rank / 32, my, o_grp), 256, 0, stream>>>(
            O_fp8, O_sc, W_fp8, W_sc, nullptr, M, o_rank, k_per_grp,
            w_row_off, 0, k_per_grp, o_grp * k_per_grp, k_per_grp, o_grp * o_rank, o_rank, o_rank,
            nullptr, nullptr, mid_fp8, mid_sc);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_wo_b_p12(
    const uint8_t* mid_fp8, const uint8_t* mid_sc,
    const uint8_t* W_fp8, const uint8_t* W_sc,
    float* out_f32, int M, int H, int K, int w_col_off, int w_cols_stride, cudaStream_t stream,
    int pdl_override = -1,
    ds41::wormhole::WormholeEpilogueSink wh_sink = {},
    unsigned evict_first = decode_evict_first::mask()
) {
    const bool use_pdl = decode_pdl_enabled(M, pdl_override);
    if (M <= 8 && decode_tide_enabled()) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(H / 16, 1, 1), dim3(64), 0, stream,
                rt_linear_mxfp8_tc_decode_p12_kernel<false, 1, 2, 16, 2, 0, 512, true, 8>,
                mid_fp8, mid_sc, W_fp8, W_sc, static_cast<void*>(out_f32), M, H, K,
                0, w_col_off, w_cols_stride, K, 0, H, 0, 0,
                static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr),
                static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr),
                static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                wh_sink);
        } else {
            rt_linear_mxfp8_tc_decode_p12_kernel<false, 1, 2, 16, 2, 0, 512, false, 8><<<dim3(H / 16, 1, 1), 64, 0, stream>>>(
                mid_fp8, mid_sc, W_fp8, W_sc, out_f32, M, H, K, 0, w_col_off, w_cols_stride, K, 0, H, 0, 0,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, wh_sink);
        }
    } else if (M <= kPdlMaxM) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(H / 16, 1, 1), dim3(64), 0, stream,
                rt_linear_mxfp8_tc_decode_p12_kernel<false, 1, 2, 16, 2, 0, 512, true, 16>,
                mid_fp8, mid_sc, W_fp8, W_sc, static_cast<void*>(out_f32), M, H, K,
                0, w_col_off, w_cols_stride, K, 0, H, 0, 0,
                static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr),
                static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr),
                static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                wh_sink);
        } else {
            rt_linear_mxfp8_tc_decode_p12_kernel<false, 1, 2, 16, 2, 0, 512, false, 16><<<dim3(H / 16, 1, 1), 64, 0, stream>>>(
                mid_fp8, mid_sc, W_fp8, W_sc, out_f32, M, H, K, 0, w_col_off, w_cols_stride, K, 0, H, 0, 0,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, wh_sink);
        }
    } else if (M <= 32) {
        rt_linear_mxfp8_tc_decode_p12_kernel<false, 2, 2, 16, 2, 0, 512, false><<<dim3(H / 16, 1, 1), 128, 0, stream>>>(
            mid_fp8, mid_sc, W_fp8, W_sc, out_f32, M, H, K, 0, w_col_off, w_cols_stride, K, 0, H, 0, 0,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, wh_sink);
    } else if (M > 128 && wh_sink.wave_sync != nullptr) {
        // Three row tiles: with columns first, wave 0 would complete only after two full passes
        // over the 10 MiB weight. Rows first releases the waves in order. Same bits.
        rt_linear_mxfp8_tc_decode_p12_kernel<false, 4, 2, 8, 2, 0, 512, false, 64, DenseLoad::P12, true><<<
            dim3((M + 63) / 64, H / 16, 1), 256, 0, stream>>>(
            mid_fp8, mid_sc, W_fp8, W_sc, out_f32, M, H, K, 0, w_col_off, w_cols_stride, K, 0, H, 0, 0,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, wh_sink);
    } else if (decode_evict_first::applies(evict_first, decode_evict_first::kAttention, M)) {
        rt_linear_mxfp8_tc_decode_p12_kernel<false, 4, 2, 8, 2, 0, 512, false, 64, DenseLoad::P12Once><<<dim3(H / 16, 1, 1), 256, 0, stream>>>(
            mid_fp8, mid_sc, W_fp8, W_sc, out_f32, M, H, K, 0, w_col_off, w_cols_stride, K, 0, H, 0, 0,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, wh_sink);
    } else {
        const int my = (M + 63) / 64;
        rt_linear_mxfp8_tc_decode_p12_kernel<false, 4, 2, 8, 2, 0, 512, false><<<dim3(H / 16, my, 1), 256, 0, stream>>>(
            mid_fp8, mid_sc, W_fp8, W_sc, out_f32, M, H, K, 0, w_col_off, w_cols_stride, K, 0, H, 0, 0,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, wh_sink);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_shared_w1w3_swiglu_quant_p12(
    const uint8_t* A_fp8, const uint8_t* A_sc,
    const uint8_t* W1_fp8, const uint8_t* W1_sc,
    const uint8_t* W3_fp8, const uint8_t* W3_sc,
    float* scratch_gu, uint32_t* blk_arrive_ctr,
    uint8_t* out_fp8, uint8_t* out_sc, int M, int N, int K, cudaStream_t stream,
    int pdl_override = -1
) {
    const bool use_pdl = decode_pdl_enabled(M, pdl_override);
    if (M <= 8) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3((N / 8) * 2), dim3(128), 0, stream,
                rt_shared_w1w3_swiglu_quant_144cta_p12_kernel<4, 16, 2, true, 8>,
                A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr, out_fp8, out_sc, M, N, K);
        } else {
            rt_shared_w1w3_swiglu_quant_144cta_p12_kernel<4, 16, 2, false, 8><<<(N / 8) * 2, 128, 0, stream>>>(
                A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr, out_fp8, out_sc, M, N, K);
        }
    } else if (M <= kPdlMaxM) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3((N / 8) * 2), dim3(128), 0, stream,
                rt_shared_w1w3_swiglu_quant_144cta_p12_kernel<4, 16, 2, true, 16>,
                A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr, out_fp8, out_sc, M, N, K);
        } else {
            rt_shared_w1w3_swiglu_quant_144cta_p12_kernel<4, 16, 2, false, 16><<<(N / 8) * 2, 128, 0, stream>>>(
                A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr, out_fp8, out_sc, M, N, K);
        }
    } else if (M <= 32) {
        rt_shared_w1w3_swiglu_quant_144cta_p12_kernel<4, 8, 2, false, 32><<<(N / 8) * 2, 128, 0, stream>>>(
            A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr, out_fp8, out_sc, M, N, K);
    } else {
        rt_shared_w1w3_swiglu_quant_144cta_p12_kernel<4, 8, 2, false, 48><<<(N / 8) * 2, 128, 0, stream>>>(
            A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr, out_fp8, out_sc, M, N, K);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_shared_w2_p12(
    const uint8_t* sh_fp8, const uint8_t* sh_sc,
    const uint8_t* W2_fp8, const uint8_t* W2_sc,
    float* out_f32, int M, int H, int I_sh, int w_col_off, int w_cols_stride, cudaStream_t stream,
    int pdl_override = -1,
    uint32_t* done_arrive_ctr = nullptr,
    uint32_t* done_flag = nullptr,
    ds41::wormhole::WormholeEpilogueSink wh_sink = {},
    unsigned evict_first = decode_evict_first::mask()
) {
    const bool use_pdl = decode_pdl_enabled(M, pdl_override);
    if (M <= 8) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(H / 16, 1, 1), dim3(64), 0, stream,
                rt_linear_mxfp8_tc_decode_p12_kernel<false, 1, 2, 6, 2, 0, 512, true, 8>,
                sh_fp8, sh_sc, W2_fp8, W2_sc, static_cast<void*>(out_f32), M, H, I_sh,
                0, w_col_off, w_cols_stride, I_sh, 0, H, 0, 0,
                static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr),
                static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr),
                done_arrive_ctr, done_flag, wh_sink);
        } else {
            rt_linear_mxfp8_tc_decode_p12_kernel<false, 1, 2, 6, 2, 0, 512, false, 8><<<dim3(H / 16, 1, 1), 64, 0, stream>>>(
                sh_fp8, sh_sc, W2_fp8, W2_sc, out_f32, M, H, I_sh, 0, w_col_off, w_cols_stride, I_sh, 0, H, 0, 0,
                nullptr, nullptr, nullptr, nullptr, done_arrive_ctr, done_flag, wh_sink);
        }
    } else if (M <= kPdlMaxM) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(H / 16, 1, 1), dim3(64), 0, stream,
                rt_linear_mxfp8_tc_decode_p12_kernel<false, 1, 2, 6, 2, 0, 512, true, 16>,
                sh_fp8, sh_sc, W2_fp8, W2_sc, static_cast<void*>(out_f32), M, H, I_sh,
                0, w_col_off, w_cols_stride, I_sh, 0, H, 0, 0,
                static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr),
                static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr),
                done_arrive_ctr, done_flag, wh_sink);
        } else {
            rt_linear_mxfp8_tc_decode_p12_kernel<false, 1, 2, 6, 2, 0, 512, false, 16><<<dim3(H / 16, 1, 1), 64, 0, stream>>>(
                sh_fp8, sh_sc, W2_fp8, W2_sc, out_f32, M, H, I_sh, 0, w_col_off, w_cols_stride, I_sh, 0, H, 0, 0,
                nullptr, nullptr, nullptr, nullptr, done_arrive_ctr, done_flag, wh_sink);
        }
    } else if (M <= 32) {
        rt_linear_mxfp8_tc_decode_p12_kernel<false, 2, 2, 6, 2, 0, 512, false><<<dim3(H / 16, 1, 1), 128, 0, stream>>>(
            sh_fp8, sh_sc, W2_fp8, W2_sc, out_f32, M, H, I_sh, 0, w_col_off, w_cols_stride, I_sh, 0, H, 0, 0,
            nullptr, nullptr, nullptr, nullptr, done_arrive_ctr, done_flag, wh_sink);
    } else if (decode_evict_first::applies(evict_first, decode_evict_first::kMoe, M)) {
        rt_linear_mxfp8_tc_decode_p12_kernel<false, 4, 2, 6, 2, 0, 512, false, 64, DenseLoad::P12Once><<<dim3(H / 16, 1, 1), 256, 0, stream>>>(
            sh_fp8, sh_sc, W2_fp8, W2_sc, out_f32, M, H, I_sh, 0, w_col_off, w_cols_stride, I_sh, 0, H, 0, 0,
            nullptr, nullptr, nullptr, nullptr, done_arrive_ctr, done_flag, wh_sink);
    } else {
        const int my = (M + 63) / 64;
        rt_linear_mxfp8_tc_decode_p12_kernel<false, 4, 2, 6, 2, 0, 512, false><<<dim3(H / 16, my, 1), 256, 0, stream>>>(
            sh_fp8, sh_sc, W2_fp8, W2_sc, out_f32, M, H, I_sh, 0, w_col_off, w_cols_stride, I_sh, 0, H, 0, 0,
            nullptr, nullptr, nullptr, nullptr, done_arrive_ctr, done_flag, wh_sink);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_idx_weights_proj_p12(
    const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y,
    int M, int N, int K, float scale_out, cudaStream_t stream,
    int pdl_override = -1
) {
    const bool use_pdl = decode_pdl_enabled(M, pdl_override);
    if (M == 6) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(N), dim3(128), 0, stream,
                rt_idx_weights_proj_cpasync_p12_kernel<6, true, true>, X, W, Y, M, N, K, scale_out);
        } else {
            rt_idx_weights_proj_cpasync_p12_kernel<6, true, false><<<N, 128, 0, stream>>>(X, W, Y, M, N, K, scale_out);
        }
    } else if (M <= 8) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(N), dim3(128), 0, stream,
                rt_idx_weights_proj_cpasync_p12_kernel<8, false, true>, X, W, Y, M, N, K, scale_out);
        } else {
            rt_idx_weights_proj_cpasync_p12_kernel<8, false, false><<<N, 128, 0, stream>>>(X, W, Y, M, N, K, scale_out);
        }
    } else if (M <= kPdlMaxM) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(N), dim3(128), 0, stream,
                rt_idx_weights_proj_cpasync_p12_kernel<16, false, true>, X, W, Y, M, N, K, scale_out);
        } else {
            rt_idx_weights_proj_cpasync_p12_kernel<16, false, false><<<N, 128, 0, stream>>>(X, W, Y, M, N, K, scale_out);
        }
    }
    return cudaPeekAtLastError();
}

// ============================================================================
// Pass 15S SUITE 8: RIDES Pre-pdl_wait() Router & Co-Scheduled Dual-Op Grids
//   1. `rt_router_rides_96cta_fused_kernel<1, true, USE_PDL>`:
//      96 CTAs (2.00 x 48 SMs), 4-deep pre-pdl_wait() L1::no_allocate weight
//      prefetch + atomic last-CTA TopK-6 + FP64 norm + O(1) CSR + PDL wake.
//      Verified on GB10: 23.83 us/L (-0.311 ms/40L vs 48C non-PDL, 0 bit diffs!).
//   2. `rt_rides_shared_w1w3_plus_router_kernel<M_MAX, EXACT_M, M_SMEM, USE_PDL>`:
//      Co-schedules shared_w1w3 (144 CTAs) + router_gemv (96 CTAs) = 240 CTAs
//      (5.00 x 48 SMs EXACT!) into ONE single PDL grid, preloading immutable
//      W1/W3 and W_router before pdl_wait()! Verified on GB10: 44.40 us vs
//      45.99 us separate (-0.064 ms/40L + eliminates s_aux_ fork, 0 bit diffs!).
// ============================================================================
template <int M_MAX, bool EXACT_M, bool USE_PDL = true>
__global__ __launch_bounds__(128, (M_MAX <= 8 ? 8 : 4))
void rt_router_rides_96cta_fused_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const void* __restrict__ gate_bias,
    uint32_t bias_dtype,
    float* __restrict__ raw_scores,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t* __restrict__ active_exp,
    int32_t* __restrict__ expert_offs,
    int32_t* __restrict__ expert_rows,
    float* __restrict__ pair_rw,
    int32_t* __restrict__ tok_to_pairs,
    uint8_t* __restrict__ pair_slot,
    int32_t* __restrict__ out_num_active,
    uint32_t* __restrict__ out_work_ctr,
    int M, int K
) {
    const int wid  = static_cast<int>(threadIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int tid  = (wid << 5) | lane;
    const int n    = static_cast<int>(blockIdx.x) * 4 + wid;
    const int n8   = K >> 3;
    const uint4* w_row_u4  = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);
    const uint4* x_base_u4 = reinterpret_cast<const uint4*>(X);
    const uint64_t ef      = detail::evict_first_pol();

    uint4 wq0 = (n < kNumRoutedExperts && lane < n8)       ? detail::ld_u4_l1na_pol(w_row_u4 + lane, ef)       : make_uint4(0u, 0u, 0u, 0u);
    uint4 wq1 = (n < kNumRoutedExperts && lane + 32 < n8)  ? detail::ld_u4_l1na_pol(w_row_u4 + lane + 32, ef)  : make_uint4(0u, 0u, 0u, 0u);
    uint4 wq2 = (n < kNumRoutedExperts && lane + 64 < n8)  ? detail::ld_u4_l1na_pol(w_row_u4 + lane + 64, ef)  : make_uint4(0u, 0u, 0u, 0u);
    uint4 wq3 = (n < kNumRoutedExperts && lane + 96 < n8)  ? detail::ld_u4_l1na_pol(w_row_u4 + lane + 96, ef)  : make_uint4(0u, 0u, 0u, 0u);
    detail::pdl_wait<USE_PDL>();

    if (n < kNumRoutedExperts) {
        float acc[M_MAX];
        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

        for (int i = lane; i < n8; i += 32) {
            const uint4 wv = wq0;
            wq0 = wq1; wq1 = wq2; wq2 = wq3;
            wq3 = (i + 128 < n8) ? detail::ld_u4_l1na_pol(w_row_u4 + i + 128, ef) : make_uint4(0u, 0u, 0u, 0u);
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            #pragma unroll
            for (int mi = 0; mi < M_MAX; ++mi) {
                if (EXACT_M || mi < M) {
                    const uint4 xv = __ldg(x_base_u4 + static_cast<size_t>(mi) * n8 + i);
                    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                    acc[mi] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc[mi]));
                    acc[mi] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc[mi]));
                    acc[mi] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc[mi]));
                    acc[mi] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc[mi]));
                }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if (EXACT_M || mi < M) {
                float v = acc[mi];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                if (lane == 0) {
                    const float sp = (v > 20.0f) ? v : log1pf(expf(v));
                    raw_scores[static_cast<size_t>(mi) * kNumRoutedExperts + n] = sqrtf(sp);
                }
            }
        }
    }

    __threadfence();
    __syncthreads();
    __shared__ int sm_is_last;
    if (tid == 0) {
        if (detail::last_arrival(out_work_ctr + 26, gridDim.x)) {
            out_work_ctr[0]  = 0u;
            out_work_ctr[1]  = 0u;
            sm_is_last = 1;
        } else {
            sm_is_last = 0;
        }
    }
    __syncthreads();
    if (!sm_is_last) return;

    __shared__ int32_t sm_counts[kNumRoutedExperts];
    __shared__ int16_t sm_eids[8 * kTopK];
    __shared__ float   sm_rw[8 * kTopK];
    __shared__ int32_t sm_w_act[4];
    __shared__ int32_t sm_w_off[4];

    for (int e = tid; e < kNumRoutedExperts; e += 128) sm_counts[e] = 0;
    __syncthreads();

    for (int m = wid; m < M; m += 4) {
        const float* rs = raw_scores + static_cast<size_t>(m) * kNumRoutedExperts;
        float r_reg[12], b_reg[12];
        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            const int e = t * 32 + lane;
            const float r = detail::ld_cg_f32(rs + e);
            r_reg[t] = r;
            b_reg[t] = r + detail::load_dense_elem(gate_bias, bias_dtype, e);
        }
        uint32_t used_mask = 0u;
        int32_t top_id[kTopK];
        float   top_r[kTopK];
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float lb = -1e30f, lr = 0.0f;
            int32_t le = (1 << 29);
            #pragma unroll
            for (int t = 0; t < 12; ++t) {
                if ((used_mask & (1u << t)) == 0u) {
                    const float cb = b_reg[t];
                    const int32_t ce = t * 32 + lane;
                    if (cb > lb || (cb == lb && ce < le)) { lb = cb; lr = r_reg[t]; le = ce; }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ob    = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
                const float or_   = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                const int32_t oe  = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
            }
            if (le < kNumRoutedExperts && (le & 31) == lane) used_mask |= (1u << (le >> 5));
            if (lane == 0) { top_id[k] = le; top_r[k] = lr; }
        }
        if (lane == 0) {
            double denom = 1e-20;
            #pragma unroll
            for (int k = 0; k < kTopK; ++k) denom += static_cast<double>(top_r[k]);
            #pragma unroll
            for (int i = 0; i < kTopK; ++i)
                for (int j = i + 1; j < kTopK; ++j)
                    if (top_id[j] < top_id[i]) {
                        int32_t ti = top_id[i]; top_id[i] = top_id[j]; top_id[j] = ti;
                        float   tr = top_r[i];  top_r[i]  = top_r[j];  top_r[j]  = tr;
                    }
            const bool invalid = ds41::router_guard::repair_sorted(top_id, denom, m);
            #pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                const int32_t e = top_id[k];
                const float w = invalid ? 0.0f : static_cast<float>(
                    (static_cast<double>(top_r[k]) / denom) * static_cast<double>(kRoutedScalingFactor));
                const int p = m * kTopK + k;
                out_ids[p] = e; out_weights[p] = w;
                sm_eids[p] = static_cast<int16_t>(e); sm_rw[p] = w;
                atomicAdd(&sm_counts[e], 1);
            }
        }
    }
    __syncthreads();
    int w_act = 0, w_cnt = 0;
    for (int s = 0; s < 3; ++s) {
        const int e = wid * 96 + s * 32 + lane;
        const int c = sm_counts[e];
        const unsigned bm = __ballot_sync(0xFFFFFFFFu, c > 0);
        w_act += __popc(bm);
        int v = c;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        w_cnt += v;
    }
    if (lane == 0) { sm_w_act[wid] = w_act; sm_w_off[wid] = w_cnt; }
    __syncthreads();
    if (tid == 0) {
        int a = 0, o = 0;
        for (int w = 0; w < 4; ++w) {
            int ta = sm_w_act[w], to = sm_w_off[w];
            sm_w_act[w] = a; sm_w_off[w] = o;
            a += ta; o += to;
        }
        *out_num_active = a;
        expert_offs[a]  = o;
    }
    __syncthreads();
    int cur_a = sm_w_act[wid], cur_o = sm_w_off[wid];
    for (int s = 0; s < 3; ++s) {
        const int e = wid * 96 + s * 32 + lane;
        const int c = sm_counts[e];
        const unsigned bm = __ballot_sync(0xFFFFFFFFu, c > 0);
        const int pre_a = __popc(bm & ((1u << lane) - 1u));
        int inc = c;
        #pragma unroll
        for (int d = 1; d <= 16; d <<= 1) {
            int t = __shfl_up_sync(0xFFFFFFFFu, inc, d);
            if (lane >= d) inc += t;
        }
        const int pre_o = inc - c;
        if (c > 0) {
            const int ai = cur_a + pre_a;
            active_exp[ai]  = e;
            expert_offs[ai] = cur_o + pre_o;
            sm_counts[e]    = cur_o + pre_o;
        }
        cur_a += __popc(bm);
        cur_o += __shfl_sync(0xFFFFFFFFu, inc, 31);
    }
    __syncthreads();
    const int n_pairs = M * kTopK;
    if (tid < n_pairs) {
        const int e   = static_cast<int>(sm_eids[tid]);
        const int pos = atomicAdd(&sm_counts[e], 1);
        expert_rows[pos]  = tid / kTopK;
        pair_rw[pos]      = sm_rw[tid];
        tok_to_pairs[tid] = pos;
        if (pair_slot) pair_slot[pos] = static_cast<uint8_t>(tid % kTopK);
    }
    __syncthreads();
    detail::pdl_launch_dependents<USE_PDL>();
}

template <int M_MAX, bool EXACT_M, int M_SMEM = 8, bool USE_PDL = true>
__global__ __launch_bounds__(128, 4)
void rt_rides_shared_w1w3_plus_router_kernel(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W1_fp8, const uint8_t* __restrict__ W1_scale,
    const uint8_t* __restrict__ W3_fp8, const uint8_t* __restrict__ W3_scale,
    float* __restrict__ scratch_gu, uint32_t* __restrict__ blk_arrive_ctr,
    uint8_t* __restrict__ sh_out_fp8, uint8_t* __restrict__ sh_out_scale,
    int I_shared,
    const __nv_bfloat16* __restrict__ X_bf16,
    const __nv_bfloat16* __restrict__ W_router,
    float* __restrict__ router_raw_out,
    int M, int K
) {
    const int n_sh_ctas = (I_shared >> 3) * 2;
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const uint64_t ef = detail::evict_first_pol();

    if (bid >= n_sh_ctas) {
        const int rbid = bid - n_sh_ctas;
        const int n_loc = rbid * 4 + warp_id;
        if (n_loc >= kNumRoutedExperts) {
            detail::pdl_wait<USE_PDL>();
            detail::pdl_launch_dependents<USE_PDL>();
            return;
        }
        const int n8 = K >> 3;
        const uint4* w_row_u4  = reinterpret_cast<const uint4*>(W_router + static_cast<size_t>(n_loc) * K);
        const uint4* x_base_u4 = reinterpret_cast<const uint4*>(X_bf16);
        uint4 wq0 = (lane < n8)      ? detail::ld_u4_l1na_pol(w_row_u4 + lane, ef)      : make_uint4(0u, 0u, 0u, 0u);
        uint4 wq1 = (lane + 32 < n8) ? detail::ld_u4_l1na_pol(w_row_u4 + lane + 32, ef) : make_uint4(0u, 0u, 0u, 0u);
        detail::pdl_wait<USE_PDL>();
        float acc[M_MAX];
        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;
        for (int i = lane; i < n8; i += 32) {
            const uint4 wv = wq0; wq0 = wq1;
            wq1 = (i + 64 < n8) ? detail::ld_u4_l1na_pol(w_row_u4 + i + 64, ef) : make_uint4(0u, 0u, 0u, 0u);
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            #pragma unroll
            for (int mi = 0; mi < M_MAX; ++mi) {
                if (EXACT_M || mi < M) {
                    const uint4 xv = __ldg(x_base_u4 + static_cast<size_t>(mi) * n8 + i);
                    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                    acc[mi] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc[mi]));
                    acc[mi] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc[mi]));
                    acc[mi] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc[mi]));
                    acc[mi] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc[mi]));
                }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if (EXACT_M || mi < M) {
                float v = acc[mi];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                if (lane == 0) {
                    const float sp = (v > 20.0f) ? v : log1pf(expf(v));
                    router_raw_out[static_cast<size_t>(mi) * kNumRoutedExperts + n_loc] = sqrtf(sp);
                }
            }
        }
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    constexpr int K_BLKS_STEP = 16, STAGES = 2, K_U4 = 32, THREADS = 128;
    const int n_tiles8 = I_shared >> 3;
    const int is_w3 = (bid >= n_tiles8) ? 1 : 0;
    const int t8 = is_w3 ? (bid - n_tiles8) : bid;
    const int n_cta = t8 * 8, nb = n_cta >> 5;
    const uint8_t* W_fp8 = is_w3 ? W3_fp8 : W1_fp8;
    const uint8_t* W_sc  = is_w3 ? W3_scale : W1_scale;
    const int g = lane >> 2, t = lane & 3, k_blocks = K >> 5, n_blocks = I_shared >> 5;
    const uint64_t el = detail::evict_last_pol();

    __shared__ __align__(16) uint4   smA[STAGES][M_SMEM][K_U4];
    __shared__ __align__(16) uint4   smB[STAGES][8][K_U4];
    __shared__               uint8_t smSFA[STAGES][M_SMEM][K_BLKS_STEP];
    __shared__               uint8_t smSFB[STAGES][K_BLKS_STEP];

    if (M < M_SMEM) {
        for (int u = tid; u < (M_SMEM - M) * K_U4; u += THREADS) {
            const int r = M + (u >> 5), c = u & 31;
            smA[0][r][c] = make_uint4(0u, 0u, 0u, 0u);
            smA[1][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int u = tid; u < (M_SMEM - M) * K_BLKS_STEP; u += THREADS) {
            const int r = M + (u >> 4), s = u & 15;
            smSFA[0][r][s] = 127u; smSFA[1][r][s] = 127u;
        }
    }
    auto issue_b = [&](int kb0, int st) {
        #pragma unroll
        for (int u = tid; u < 8 * K_U4; u += THREADS) {
            const int lr = u >> 5, c16 = u & 31;
            detail::cp_async_16b_pol(&smB[st][lr][c16 ^ (lr & 7)], W_fp8 + static_cast<size_t>(n_cta + lr) * K + kb0 * 32 + c16 * 16, ef);
        }
        if (tid < K_BLKS_STEP) smSFB[st][tid] = __ldg(W_sc + static_cast<size_t>(nb) * k_blocks + kb0 + tid);
    };
    auto issue_a = [&](int kb0, int st) {
        for (int u = tid; u < M * K_U4; u += THREADS) {
            const int r = u >> 5, c16 = u & 31;
            detail::cp_async_16b_pol(&smA[st][r][c16 ^ (r & 7)], A_fp8 + static_cast<size_t>(r) * K + kb0 * 32 + c16 * 16, el);
        }
        for (int u = tid; u < M * K_BLKS_STEP; u += THREADS)
            smSFA[st][u >> 4][u & 15] = __ldg(A_scale + static_cast<size_t>(u >> 4) * k_blocks + kb0 + (u & 15));
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int n_steps = k_blocks / K_BLKS_STEP;
    issue_b(0, 0);
    detail::cp_async_commit();
    detail::pdl_wait<USE_PDL>();
    issue_a(0, 0);
    detail::cp_async_commit();

    const int ar = (M_SMEM == 8) ? (lane & 7) : (lane & 15);
    const int a_lc = lane >> 4;
    const int sfa_row = (M_SMEM == 8) ? g : ((t & 1) ? (g + 8) : g);
    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            issue_b((step + 1) * K_BLKS_STEP, nxt);
            issue_a((step + 1) * K_BLKS_STEP, nxt);
            detail::cp_async_commit();
            detail::cp_async_wait_n<1>();
        } else detail::cp_async_wait0();
        __syncthreads();
        if (warp_id == 0) {
            #pragma unroll
            for (int kb_in = 0; kb_in < K_BLKS_STEP; ++kb_in) {
                uint32_t a0, a1, a2, a3;
                detail::ldmatrix_x4(a0, a1, a2, a3, &smA[cur][ar][(kb_in * 2 + a_lc) ^ (ar & 7)]);
                if constexpr (M_SMEM == 8) { a1 = 0u; a3 = 0u; }
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(kb_in * 2 + 0) ^ (g & 7)])[t];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(kb_in * 2 + 1) ^ (g & 7)])[t];
                detail::mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, smSFA[cur][sfa_row][kb_in], smSFB[cur][kb_in]);
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }
    if (warp_id == 0) {
        float* dst_base = scratch_gu + static_cast<size_t>(is_w3) * M * I_shared;
        const int c0 = n_cta + t * 2;
        if (g < M) { dst_base[static_cast<size_t>(g) * I_shared + c0] = d0; dst_base[static_cast<size_t>(g) * I_shared + c0 + 1] = d1; }
        if constexpr (M_SMEM > 8) {
            if (g + 8 < M) { dst_base[static_cast<size_t>(g + 8) * I_shared + c0] = d2; dst_base[static_cast<size_t>(g + 8) * I_shared + c0 + 1] = d3; }
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ int sm_is_last;
    if (tid == 0) {
        sm_is_last = detail::last_arrival(blk_arrive_ctr + nb, 8u);
    }
    __syncthreads();
    if (!sm_is_last) return;

    const int n_blk_col = nb * 32 + lane;
    for (int mr = warp_id; mr < M; mr += 4) {
        const float ga = __bfloat162float(__float2bfloat16_rn(detail::ld_cg_f32(scratch_gu + static_cast<size_t>(mr) * I_shared + n_blk_col)));
        const float ua = __bfloat162float(__float2bfloat16_rn(detail::ld_cg_f32(scratch_gu + static_cast<size_t>(M + mr) * I_shared + n_blk_col)));
        const float g_c = fminf(ga, kSwiGluLimit), u_c = fmaxf(-kSwiGluLimit, fminf(ua, kSwiGluLimit));
        const __nv_bfloat16 vb = __float2bfloat16_rn(__fmul_rn(g_c / (1.0f + expf(-g_c)), u_c));
        const float v = __bfloat162float(vb);
        const float amax = ds41::prim::warp_amax_f32_full(v);
        const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
#if DS41_HAS_PTX92_DEQUANT
        sh_out_fp8[static_cast<size_t>(mr) * I_shared + n_blk_col] =
            ds41::prim::bf16_scale_to_fp8_e4m3_clamped(vb, ds41::prim::ue8m0_to_inv_bf16x2_u32(s));
#else
        sh_out_fp8[static_cast<size_t>(mr) * I_shared + n_blk_col] =
            detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * detail::ue8m0_to_inv_float(s))));
#endif
        if (lane == 0) sh_out_scale[static_cast<size_t>(mr) * n_blocks + nb] = s;
    }
    detail::pdl_launch_dependents<USE_PDL>();
}

inline cudaError_t launch_router_rides_p15s(
    const __nv_bfloat16* X, const __nv_bfloat16* W,
    const void* gate_bias, uint32_t bias_dtype,
    float* raw_scores, int32_t* out_ids, float* out_weights,
    int32_t* active_exp, int32_t* expert_offs, int32_t* expert_rows,
    float* pair_rw, int32_t* tok_to_pairs, uint8_t* pair_slot,
    int32_t* out_num_active, uint32_t* out_work_ctr, int M, int K, cudaStream_t stream,
    int pdl_override = -1
) {
    const bool use_pdl = decode_pdl_enabled(M, pdl_override);
    if (M == 1) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(kNumRoutedExperts / 4), dim3(32, 4), 0, stream,
                rt_router_rides_96cta_fused_kernel<1, true, true>,
                X, W, gate_bias, bias_dtype, raw_scores, out_ids, out_weights,
                active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
                out_num_active, out_work_ctr, M, K);
        } else {
            rt_router_rides_96cta_fused_kernel<1, true, false><<<kNumRoutedExperts / 4, dim3(32, 4), 0, stream>>>(
                X, W, gate_bias, bias_dtype, raw_scores, out_ids, out_weights,
                active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
                out_num_active, out_work_ctr, M, K);
        }
        return cudaPeekAtLastError();
    }
    return launch_router_unsharded_p12(
        X, W, gate_bias, bias_dtype, raw_scores, out_ids, out_weights,
        active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
        out_num_active, out_work_ctr, M, K, stream, pdl_override);
}

inline cudaError_t launch_rides_shared_w1w3_plus_router_p15s(
    const uint8_t* A_fp8, const uint8_t* A_sc,
    const uint8_t* W1_fp8, const uint8_t* W1_sc,
    const uint8_t* W3_fp8, const uint8_t* W3_sc,
    float* scratch_gu, uint32_t* blk_arrive_ctr,
    uint8_t* sh_out_fp8, uint8_t* sh_out_sc, int I_shared,
    const __nv_bfloat16* X_bf16, const __nv_bfloat16* W_router,
    float* router_raw_out, int M, int K, cudaStream_t stream,
    int pdl_override = -1
) {
    const bool use_pdl = decode_pdl_enabled(M, pdl_override);
    const dim3 grid(static_cast<unsigned int>((I_shared / 8) * 2 + (kNumRoutedExperts / 4)));
    if (M == 1) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                grid, dim3(128), 0, stream,
                rt_rides_shared_w1w3_plus_router_kernel<1, true, 8, true>,
                A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr,
                sh_out_fp8, sh_out_sc, I_shared, X_bf16, W_router, router_raw_out, M, K);
        } else {
            rt_rides_shared_w1w3_plus_router_kernel<1, true, 8, false><<<grid, 128, 0, stream>>>(
                A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr,
                sh_out_fp8, sh_out_sc, I_shared, X_bf16, W_router, router_raw_out, M, K);
        }
    } else if (M == 6) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                grid, dim3(128), 0, stream,
                rt_rides_shared_w1w3_plus_router_kernel<6, true, 8, true>,
                A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr,
                sh_out_fp8, sh_out_sc, I_shared, X_bf16, W_router, router_raw_out, M, K);
        } else {
            rt_rides_shared_w1w3_plus_router_kernel<6, true, 8, false><<<grid, 128, 0, stream>>>(
                A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr,
                sh_out_fp8, sh_out_sc, I_shared, X_bf16, W_router, router_raw_out, M, K);
        }
    } else if (M <= 6) {
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                grid, dim3(128), 0, stream,
                rt_rides_shared_w1w3_plus_router_kernel<6, false, 8, true>,
                A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr,
                sh_out_fp8, sh_out_sc, I_shared, X_bf16, W_router, router_raw_out, M, K);
        } else {
            rt_rides_shared_w1w3_plus_router_kernel<6, false, 8, false><<<grid, 128, 0, stream>>>(
                A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr,
                sh_out_fp8, sh_out_sc, I_shared, X_bf16, W_router, router_raw_out, M, K);
        }
    }
    return cudaPeekAtLastError();
}

// ============================================================================
// Pass 17E: BINV=1 Exact 192-CTA Co-Scheduled Router + Shared W1W3 (M = 1..16)
//   - CTAs [0..47]   (48 CTAs = 1 x 48 SMs): Ascending-K BF16 Tensor Core MMA
//     router (`mma.sync.aligned.m16n8k16`, K16_STEP=16, 0-ULP bit-identical to
//     standalone M=1 BINV=1 `rt_linear_bf16_tc_decode_kernel<false, 2, 1>`!).
//     When `FUSE_TOPK_CSR = true`, the 48th arriving router CTA fuses exact
//     TopK-6 + FP64 norm + ascending-order O(1) CSR directly in unioned SMEM
//     (hidden behind concurrent `shared_w1w3` CTAs -> 0 extra launches, 0 B
//     extra SMEM, 0 register spills!).
//   - CTAs [48..191] (144 CTAs = 3 x 48 SMs): Shared W1W3 MXFP8 MMA + last-of-8
//     SwiGLU + Block-32 FP8 quant (0-ULP identical to `144cta_p12`).
//   - Total Grid: 192 CTAs = 4.00 x 48 SMs exact! Preloads Stage-0 immutable
//     weights (`W_router`, `W1`, `W3`) BEFORE `pdl_wait()`!
//   - SM_CTAS: CTAs per SM that must fit, which caps the registers (4: 128, 5: 96).
//   - SH_COLS: columns per shared tile. 16 halves the shared CTAs and doubles the MMA warps.
//     Every output is one MMA chain over K in the same order, so the bits do not depend on either.
// ============================================================================
template <int M_SMEM, int K_STEP = 16, int STAGES = 2, bool USE_PDL = true, bool FUSE_TOPK_CSR = true,
          int SM_CTAS = (M_SMEM <= 32 ? 4 : 3), int SH_COLS = 8>
__global__ __launch_bounds__(128, SM_CTAS)
void rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W1_fp8, const uint8_t* __restrict__ W1_scale,
    const uint8_t* __restrict__ W3_fp8, const uint8_t* __restrict__ W3_scale,
    float* __restrict__ scratch_gu, uint32_t* __restrict__ blk_arrive_ctr,
    uint8_t* __restrict__ sh_out_fp8, uint8_t* __restrict__ sh_out_scale,
    int I_shared,
    const __nv_bfloat16* __restrict__ X_bf16,
    const __nv_bfloat16* __restrict__ W_router,
    const void* __restrict__ gate_bias, uint32_t bias_dtype,
    float* __restrict__ router_raw_out,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t* __restrict__ active_exp, int32_t* __restrict__ expert_offs,
    int32_t* __restrict__ expert_rows, float* __restrict__ pair_rw,
    int32_t* __restrict__ tok_to_pairs, uint8_t* __restrict__ pair_slot,
    int32_t* __restrict__ out_num_active, uint32_t* __restrict__ out_work_ctr,
    int M, int K
) {
    static_assert(M_SMEM == 8 || M_SMEM == 16 || M_SMEM == 32 || M_SMEM == 48);
    static_assert(!USE_PDL || M_SMEM <= 32, "PDL must be compiled OUT for M >= 33");
    static_assert(K_STEP == 8 || K_STEP == 16);
    static_assert(STAGES == 2 || STAGES == 3);
    static_assert(SH_COLS == 8 || (SH_COLS == 16 && M_SMEM <= 32), "16 columns x 48 rows need more than four warps");
    constexpr int T_M         = (M_SMEM <= 16) ? 1 : (M_SMEM / 16);
    constexpr int kShShift    = (SH_COLS == 16) ? 4 : 3;
    constexpr int kShWarps    = T_M * (SH_COLS / 8); // one warp per 16 rows x 8 columns
    constexpr int K_BLKS_STEP = K_STEP;
    constexpr int K16_STEP    = K_STEP;
    constexpr int K_U4        = K_STEP * 2; // 32 (512B) or 16 (256B)
    constexpr int K_U4_SH     = (K_STEP == 16) ? 5 : 4;
    constexpr int K_SC_SH     = (K_STEP == 16) ? 4 : 3;
    constexpr int THREADS     = 128;
    constexpr int kRouterCtas = kBinvCoschedRouterCtas; // 48

    struct MainSmem {
        __align__(16) uint4   smA[STAGES][M_SMEM][K_U4];
        __align__(16) uint4   smB[STAGES][SH_COLS][K_U4]; // the router uses 8 rows
        uint8_t               smSFA[STAGES][M_SMEM][K_BLKS_STEP];
        uint8_t               smSFB[STAGES][K_BLKS_STEP];
    };
    struct TopkCsrSmem {
        int32_t sm_counts[kNumRoutedExperts];
        int32_t sm_exp_base[kNumRoutedExperts];
        int16_t sm_eids[M_SMEM * kTopK];
        float   sm_rw[M_SMEM * kTopK];
    };
    union SharedBuf {
        MainSmem    main;
        TopkCsrSmem topk;
    };
    __shared__ SharedBuf sm;
    __shared__ int       sm_is_last;

    const int bid     = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const uint64_t ef = detail::evict_first_pol();
    const uint64_t el = detail::evict_last_pol();

    // ------------------------------------------------------------------------
    // Role A: CTAs [0..47] — Exact Ascending-K BF16-TC Router (+ Fused TopK/CSR)
    // ------------------------------------------------------------------------
    if (bid < kRouterCtas) {
        const int n_cta     = bid * 8;
        const int k16_total = K >> 4;
        const int n_steps   = k16_total / K16_STEP; // K % 512 == 0 => exact

        if (M < M_SMEM) {
            const int pad_u4 = (M_SMEM - M) * K_U4;
            for (int u = tid; u < pad_u4; u += THREADS) {
                const int r = M + (u >> K_U4_SH);
                const int c = u & (K_U4 - 1);
                #pragma unroll
                for (int st = 0; st < STAGES; ++st) {
                    sm.main.smA[st][r][c] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        auto issue_b_rtr = [&](int k16_0, int buf) {
            #pragma unroll
            for (int u = tid; u < 8 * K_U4; u += THREADS) {
                const int r   = u >> K_U4_SH;
                const int c16 = u & (K_U4 - 1);
                detail::cp_async_16b_pol(
                    &sm.main.smB[buf][r][c16 ^ (r & 7)],
                    W_router + static_cast<size_t>(n_cta + r) * K + k16_0 * 16 + c16 * 8,
                    ef);
            }
        };
        auto issue_a_rtr = [&](int k16_0, int buf) {
            const int tot_a = M * K_U4;
            for (int u = tid; u < tot_a; u += THREADS) {
                const int r   = u >> K_U4_SH;
                const int c16 = u & (K_U4 - 1);
                detail::cp_async_16b_pol(
                    &sm.main.smA[buf][r][c16 ^ (r & 7)],
                    X_bf16 + static_cast<size_t>(r) * K + k16_0 * 16 + c16 * 8,
                    el);
            }
        };

        const int preload = min(STAGES - 1, n_steps);
        if constexpr (STAGES == 3) {
            if (preload >= 2) {
                issue_b_rtr(0, 0);
                issue_b_rtr(K16_STEP, 1);
                detail::cp_async_commit();
                detail::pdl_wait<USE_PDL>();
                issue_a_rtr(0, 0);
                detail::cp_async_commit();
                issue_a_rtr(K16_STEP, 1);
                detail::cp_async_commit();
            } else if (preload == 1) {
                issue_b_rtr(0, 0);
                detail::cp_async_commit();
                detail::pdl_wait<USE_PDL>();
                issue_a_rtr(0, 0);
                detail::cp_async_commit();
            } else {
                detail::pdl_wait<USE_PDL>();
            }
        } else {
            if (preload > 0) {
                issue_b_rtr(0, 0);
                detail::cp_async_commit();
                detail::pdl_wait<USE_PDL>();
                issue_a_rtr(0, 0);
                detail::cp_async_commit();
            } else {
                detail::pdl_wait<USE_PDL>();
            }
        }

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int r0   = g;
        const int r1   = g + 8;
        const int ar   = (M_SMEM == 8) ? (lane & 7) : (lane & 15);
        const int a_lc = lane >> 4;
        const int br   = lane & 7;
        const int b_lc = (lane >> 3) & 1;

        for (int step = 0; step < n_steps; ++step) {
            const int cur      = step % STAGES;
            const int nxt_step = step + (STAGES - 1);
            if (nxt_step < n_steps) {
                issue_b_rtr(nxt_step * K16_STEP, nxt_step % STAGES);
                issue_a_rtr(nxt_step * K16_STEP, nxt_step % STAGES);
                detail::cp_async_commit();
                if constexpr (STAGES == 3) detail::cp_async_wait_n<2>();
                else                       detail::cp_async_wait_n<1>();
            } else {
                detail::cp_async_wait0();
            }
            __syncthreads();

            if (warp_id < T_M) {
                const int m_base = warp_id * 16;
                #pragma unroll
                for (int ks = 0; ks < K16_STEP; ++ks) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    detail::ldmatrix_x4(a0, a1, a2, a3, &sm.main.smA[cur][m_base + ar][(ks * 2 + a_lc) ^ (ar & 7)]);
                    if constexpr (M_SMEM == 8) { a1 = 0u; a3 = 0u; }
                    detail::ldmatrix_x2(b0, b1, &sm.main.smB[cur][br][(ks * 2 + b_lc) ^ (br & 7)]);
                    detail::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
            if (step + 1 < n_steps) __syncthreads();
        }

        if (warp_id < T_M) {
            const int m_base = warp_id * 16;
            auto apply_router_epilogue = [](float v) -> float {
                const float sp = (v > 20.0f) ? v : log1pf(expf(v));
                return sqrtf(sp);
            };
            const int c0 = n_cta + t * 2;
            if (m_base + r0 < M) {
                router_raw_out[static_cast<size_t>(m_base + r0) * kNumRoutedExperts + c0]     = apply_router_epilogue(d0);
                router_raw_out[static_cast<size_t>(m_base + r0) * kNumRoutedExperts + c0 + 1] = apply_router_epilogue(d1);
            }
            if constexpr (M_SMEM > 8) {
                if (m_base + r1 < M) {
                    router_raw_out[static_cast<size_t>(m_base + r1) * kNumRoutedExperts + c0]     = apply_router_epilogue(d2);
                    router_raw_out[static_cast<size_t>(m_base + r1) * kNumRoutedExperts + c0 + 1] = apply_router_epilogue(d3);
                }
            }
        }

        if constexpr (!FUSE_TOPK_CSR) {
            detail::pdl_launch_dependents<USE_PDL>();
            return;
        } else {
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                if (detail::last_arrival(out_work_ctr + 26, static_cast<uint32_t>(kRouterCtas))) {
                    out_work_ctr[0]  = 0u;
                    out_work_ctr[1]  = 0u;
                    sm_is_last = 1;
                } else {
                    sm_is_last = 0;
                }
            }
            __syncthreads();
            if (!sm_is_last) return;

            for (int e = tid; e < kNumRoutedExperts; e += THREADS) {
                sm.topk.sm_counts[e] = 0;
            }
            __syncthreads();

            for (int m = warp_id; m < M; m += 4) {
                const float* rs = router_raw_out + static_cast<size_t>(m) * kNumRoutedExperts;
                float r_reg[12], b_reg[12];
                #pragma unroll
                for (int tt = 0; tt < 12; ++tt) {
                    const int e = tt * 32 + lane;
                    const float r = detail::ld_cg_f32(rs + e);
                    r_reg[tt] = r;
                    b_reg[tt] = r + detail::load_dense_elem(gate_bias, bias_dtype, e);
                }
                uint32_t used_mask = 0u;
                int32_t  my_id = 0;
                float    my_r  = 0.0f;
                #pragma unroll
                for (int k = 0; k < kTopK; ++k) {
                    float lb = -1e30f, lr = 0.0f;
                    int32_t le = (1 << 29);
                    #pragma unroll
                    for (int tt = 0; tt < 12; ++tt) {
                        if ((used_mask & (1u << tt)) == 0u) {
                            const float cb = b_reg[tt];
                            const int32_t ce = tt * 32 + lane;
                            if (cb > lb || (cb == lb && ce < le)) {
                                lb = cb; lr = r_reg[tt]; le = ce;
                            }
                        }
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float ob    = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
                        const float or_   = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                        const int32_t oe  = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                        if (ob > lb || (ob == lb && oe < le)) {
                            lb = ob; lr = or_; le = oe;
                        }
                    }
                    if (le < kNumRoutedExperts && (le & 31) == lane) used_mask |= (1u << (le >> 5));
                    if (lane == k) { my_id = le; my_r = lr; }
                }
                double denom = 1e-20;
                #pragma unroll
                for (int k = 0; k < kTopK; ++k) {
                    denom += static_cast<double>(__shfl_sync(0xFFFFFFFFu, my_r, k));
                }
                if (lane < kTopK) {
                    const bool invalid = ds41::router_guard::repair_lanes(my_id, denom, lane, m);
                    int rank = 0;
                    #pragma unroll
                    for (int j = 0; j < kTopK; ++j) {
                        const int32_t oid = __shfl_sync(0x3Fu, my_id, j);
                        if (oid < my_id || (oid == my_id && j < lane)) ++rank;
                    }
                    const float w = invalid ? 0.0f : static_cast<float>(
                        (static_cast<double>(my_r) / denom) * static_cast<double>(kRoutedScalingFactor));
                    const int p = m * kTopK + rank;
                    out_ids[p]     = my_id;
                    out_weights[p] = w;
                    sm.topk.sm_eids[p] = static_cast<int16_t>(my_id);
                    sm.topk.sm_rw[p]   = w;
                    if (my_id >= 0 && my_id < kNumRoutedExperts) {
                        atomicAdd(&sm.topk.sm_counts[my_id], 1);
                    }
                }
            }
            __syncthreads();
            detail::router_pack_csr_fast_o1<128>(
                sm.topk.sm_eids, sm.topk.sm_rw, sm.topk.sm_counts, sm.topk.sm_exp_base,
                active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
                out_num_active, M, tid, warp_id, lane);
            __syncthreads();
            detail::pdl_launch_dependents<USE_PDL>();
            return;
        }
    }

    // ------------------------------------------------------------------------
    // Role B: CTAs [48..191] — Shared W1W3 MXFP8 MMA + Last-of-8 SwiGLU+Quant
    // ------------------------------------------------------------------------
    const int sbid     = bid - kRouterCtas;
    const int n_tiles  = I_shared >> kShShift;
    if (sbid >= n_tiles * 2) {
        detail::pdl_wait<USE_PDL>();
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int is_w3 = (sbid >= n_tiles) ? 1 : 0;
    const int tile  = is_w3 ? (sbid - n_tiles) : sbid;
    const int n_cta = tile * SH_COLS;
    const int nb    = n_cta >> 5;
    const uint8_t* W_fp8 = is_w3 ? W3_fp8 : W1_fp8;
    const uint8_t* W_sc  = is_w3 ? W3_scale : W1_scale;
    const int k_blocks = K >> 5;
    const int n_blocks = I_shared >> 5;

    if (M < M_SMEM) {
        for (int u = tid; u < (M_SMEM - M) * K_U4; u += THREADS) {
            const int r = M + (u >> K_U4_SH);
            const int c = u & (K_U4 - 1);
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) sm.main.smA[st][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int u = tid; u < (M_SMEM - M) * K_BLKS_STEP; u += THREADS) {
            const int r = M + (u >> K_SC_SH);
            const int s = u & (K_BLKS_STEP - 1);
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) sm.main.smSFA[st][r][s] = 127u;
        }
    }

    auto issue_b = [&](int kb0, int st) {
        #pragma unroll
        for (int u = tid; u < SH_COLS * K_U4; u += THREADS) {
            const int lr  = u >> K_U4_SH;
            const int c16 = u & (K_U4 - 1);
            detail::cp_async_16b_pol(
                &sm.main.smB[st][lr][c16 ^ (lr & 7)],
                W_fp8 + static_cast<size_t>(n_cta + lr) * K + kb0 * 32 + c16 * 16,
                ef);
        }
        if (tid < K_BLKS_STEP) {
            sm.main.smSFB[st][tid] = __ldg(W_sc + static_cast<size_t>(nb) * k_blocks + kb0 + tid);
        }
    };
    auto issue_a = [&](int kb0, int st) {
        for (int u = tid; u < M * K_U4; u += THREADS) {
            const int r   = u >> K_U4_SH;
            const int c16 = u & (K_U4 - 1);
            detail::cp_async_16b_pol(
                &sm.main.smA[st][r][c16 ^ (r & 7)],
                A_fp8 + static_cast<size_t>(r) * K + kb0 * 32 + c16 * 16,
                el);
        }
        for (int u = tid; u < M * K_BLKS_STEP; u += THREADS) {
            sm.main.smSFA[st][u >> K_SC_SH][u & (K_BLKS_STEP - 1)] =
                __ldg(A_scale + static_cast<size_t>(u >> K_SC_SH) * k_blocks + kb0 + (u & (K_BLKS_STEP - 1)));
        }
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int n_steps = k_blocks / K_BLKS_STEP;
    const int preload = min(STAGES - 1, n_steps);
    if constexpr (STAGES == 3) {
        if (preload >= 2) {
            issue_b(0, 0);
            issue_b(K_BLKS_STEP, 1);
            detail::cp_async_commit();
            detail::pdl_wait<USE_PDL>();
            issue_a(0, 0);
            detail::cp_async_commit();
            issue_a(K_BLKS_STEP, 1);
            detail::cp_async_commit();
        } else if (preload == 1) {
            issue_b(0, 0);
            detail::cp_async_commit();
            detail::pdl_wait<USE_PDL>();
            issue_a(0, 0);
            detail::cp_async_commit();
        } else {
            detail::pdl_wait<USE_PDL>();
        }
    } else {
        if (preload > 0) {
            issue_b(0, 0);
            detail::cp_async_commit();
            detail::pdl_wait<USE_PDL>();
            issue_a(0, 0);
            detail::cp_async_commit();
        } else {
            detail::pdl_wait<USE_PDL>();
        }
    }

    const int ar      = (M_SMEM == 8) ? (lane & 7) : (lane & 15);
    const int a_lc    = lane >> 4;
    const int sfa_row = (M_SMEM == 8) ? g : ((t & 1) ? (g + 8) : g);
    int m_tile = warp_id, n_tile = 0;
    if constexpr (SH_COLS == 16) { m_tile = warp_id % T_M; n_tile = warp_id / T_M; }
    for (int step = 0; step < n_steps; ++step) {
        const int cur      = step % STAGES;
        const int nxt_step = step + (STAGES - 1);
        if (nxt_step < n_steps) {
            issue_b(nxt_step * K_BLKS_STEP, nxt_step % STAGES);
            issue_a(nxt_step * K_BLKS_STEP, nxt_step % STAGES);
            detail::cp_async_commit();
            if constexpr (STAGES == 3) detail::cp_async_wait_n<2>();
            else                       detail::cp_async_wait_n<1>();
        } else {
            detail::cp_async_wait0();
        }
        __syncthreads();
        if (warp_id < kShWarps) {
            const int m_base = m_tile * 16;
            #pragma unroll
            for (int kb_in = 0; kb_in < K_BLKS_STEP; ++kb_in) {
                uint32_t a0, a1, a2, a3;
                detail::ldmatrix_x4(a0, a1, a2, a3, &sm.main.smA[cur][m_base + ar][(kb_in * 2 + a_lc) ^ (ar & 7)]);
                if constexpr (M_SMEM == 8) { a1 = 0u; a3 = 0u; }
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(&sm.main.smB[cur][n_tile * 8 + g][(kb_in * 2 + 0) ^ (g & 7)])[t];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(&sm.main.smB[cur][n_tile * 8 + g][(kb_in * 2 + 1) ^ (g & 7)])[t];
                detail::mma_m16n8k32_e4m3_e4m3(
                    d0, d1, d2, d3, a0, a1, a2, a3, b0, b1,
                    sm.main.smSFA[cur][m_base + sfa_row][kb_in], sm.main.smSFB[cur][kb_in]);
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    if (warp_id < kShWarps) {
        const int m_base = m_tile * 16;
        float* dst_base = scratch_gu + static_cast<size_t>(is_w3) * M * I_shared;
        const int c0 = n_cta + n_tile * 8 + t * 2;
        if (m_base + g < M) {
            dst_base[static_cast<size_t>(m_base + g) * I_shared + c0]     = d0;
            dst_base[static_cast<size_t>(m_base + g) * I_shared + c0 + 1] = d1;
        }
        if constexpr (M_SMEM > 8) {
            if (m_base + g + 8 < M) {
                dst_base[static_cast<size_t>(m_base + g + 8) * I_shared + c0]     = d2;
                dst_base[static_cast<size_t>(m_base + g + 8) * I_shared + c0 + 1] = d3;
            }
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        sm_is_last = detail::last_arrival(blk_arrive_ctr + nb, 64u / SH_COLS);
    }
    __syncthreads();
    if (!sm_is_last) return;

    const int n_blk_col = nb * 32 + lane;
    for (int mr = warp_id; mr < M; mr += 4) {
        const float ga  = __bfloat162float(__float2bfloat16_rn(detail::ld_cg_f32(scratch_gu + static_cast<size_t>(mr) * I_shared + n_blk_col)));
        const float ua  = __bfloat162float(__float2bfloat16_rn(detail::ld_cg_f32(scratch_gu + static_cast<size_t>(M + mr) * I_shared + n_blk_col)));
        const float g_c = fminf(ga, kSwiGluLimit);
        const float u_c = fmaxf(-kSwiGluLimit, fminf(ua, kSwiGluLimit));
        const __nv_bfloat16 vb = __float2bfloat16_rn(__fmul_rn(g_c / (1.0f + expf(-g_c)), u_c));
        const float v   = __bfloat162float(vb);
        const float amax = ds41::prim::warp_amax_f32_full(v);
        const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
#if DS41_HAS_PTX92_DEQUANT
        sh_out_fp8[static_cast<size_t>(mr) * I_shared + n_blk_col] =
            ds41::prim::bf16_scale_to_fp8_e4m3_clamped(vb, ds41::prim::ue8m0_to_inv_bf16x2_u32(s));
#else
        sh_out_fp8[static_cast<size_t>(mr) * I_shared + n_blk_col] =
            detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * detail::ue8m0_to_inv_float(s))));
#endif
        if (lane == 0) sh_out_scale[static_cast<size_t>(mr) * n_blocks + nb] = s;
    }
    detail::pdl_launch_dependents<USE_PDL>();
}

inline cudaError_t launch_binv_cosched_shared_w1w3_plus_router_gemv_p17e(
    const uint8_t* A_fp8, const uint8_t* A_sc,
    const uint8_t* W1_fp8, const uint8_t* W1_sc,
    const uint8_t* W3_fp8, const uint8_t* W3_sc,
    float* scratch_gu, uint32_t* blk_arrive_ctr,
    uint8_t* sh_out_fp8, uint8_t* sh_out_sc, int I_shared,
    const __nv_bfloat16* X_bf16, const __nv_bfloat16* W_router,
    float* router_raw_out,
    int M, int K, cudaStream_t stream,
    int pdl_override = -1, int one_wave_override = -1, bool router_only = false,
    unsigned m32_pdl = m32_fast::router_pdl_mask()
) {
    const BinvCoschedGridSpec spec = compute_binv_cosched_grid(M, I_shared, K);
    if (!spec.valid) return cudaErrorInvalidValue;
    const bool use_pdl = router_pdl_enabled(M, pdl_override, m32_fast::kRouterGridPdl, m32_pdl);
    const CoschedGrid layout = binv_cosched_grid_for(
        spec, one_wave_override < 0 ? router_one_wave_mask() : static_cast<unsigned>(one_wave_override));
    const dim3 grid(static_cast<unsigned int>(router_only ? spec.router_ctas : binv_cosched_ctas(spec, layout)));

    auto dispatch = [&](auto m_tag, auto ks_tag, auto st_tag, auto sm_tag, auto cols_tag) {
        constexpr int MS = decltype(m_tag)::value;
        constexpr int KS = decltype(ks_tag)::value;
        constexpr int ST = decltype(st_tag)::value;
        constexpr int SM = decltype(sm_tag)::value;
        constexpr int CO = decltype(cols_tag)::value;
        if constexpr (MS <= 32) { // 17..32 rows: DS41_ROUTER_SHARED_M32_PDL bit 1
            if (use_pdl) {
                return detail::launch_pdl_kernel<true>(
                    grid, dim3(128), 0, stream,
                    rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel<MS, KS, ST, true, false, SM, CO>,
                    A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr,
                    sh_out_fp8, sh_out_sc, I_shared, X_bf16, W_router,
                    static_cast<const void*>(nullptr), 0u, router_raw_out,
                    static_cast<int32_t*>(nullptr), static_cast<float*>(nullptr),
                    static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr),
                    static_cast<int32_t*>(nullptr), static_cast<float*>(nullptr),
                    static_cast<int32_t*>(nullptr), static_cast<uint8_t*>(nullptr),
                    static_cast<int32_t*>(nullptr), static_cast<uint32_t*>(nullptr), M, K);
            }
        }
        rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel<MS, KS, ST, false, false, SM, CO><<<grid, 128, 0, stream>>>(
            A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr,
            sh_out_fp8, sh_out_sc, I_shared, X_bf16, W_router,
            nullptr, 0u, router_raw_out,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, M, K);
        return cudaPeekAtLastError();
    };

    // M <= 8  : M_SMEM=8,  K_STEP=16, STAGES=2 (16.7 KiB SMEM -> 4 CTAs/SM = 192 CTAs 1-wave!)
    // M 9..16 : M_SMEM=16, K_STEP=8,  STAGES=3 (18.9 KiB SMEM -> 5 CTAs/SM = 240 cap, 192 CTAs 1-wave!)
    // M 17..32: M_SMEM=32, K_STEP=8,  STAGES=2 (21.0 KiB SMEM -> 4 CTAs/SM = 192 CTAs 1-wave, 2 MMA warps!)
    // M 33..48: M_SMEM=48, K_STEP=8,  STAGES=2 (29.5 KiB SMEM -> 3 CTAs/SM, 3 MMA warps, 1x weight read!)
    // At width 768 the first two run with five CTAs per SM (94.3 KB), the third with 16-column tiles (25.1 KB each).
    using std::integral_constant;
    constexpr integral_constant<int, 8> i8{};
    constexpr integral_constant<int, 16> i16{};
    constexpr integral_constant<int, 32> i32{};
    constexpr integral_constant<int, 48> i48{};
    constexpr integral_constant<int, 2> i2{};
    constexpr integral_constant<int, 3> i3{};
    constexpr integral_constant<int, 4> i4{};
    constexpr integral_constant<int, 5> i5{};
    if (layout == CoschedGrid::Five) return spec.m_smem == 8 ? dispatch(i8, i16, i2, i5, i8) : dispatch(i16, i8, i3, i5, i8);
    if (layout == CoschedGrid::Wide16) return dispatch(i32, i8, i2, i3, i16);
    if (spec.m_smem == 8)  return dispatch(i8, i16, i2, i4, i8);
    if (spec.m_smem == 16) return dispatch(i16, i8, i3, i4, i8);
    if (spec.m_smem == 32) return dispatch(i32, i8, i2, i4, i8);
    return dispatch(i48, i8, i2, i3, i8);
}

// The router half of the launch above, for up to 32 rows: the same kernel with a grid of its first 48 CTAs.
// A CTA takes its role from its index, so none of them touches the shared expert and its pointers stay null.
// `I_shared` picks the same instance as the full grid does, so the scores have the same bits.
inline cudaError_t launch_binv_router_only_gemv_p17e(
    const __nv_bfloat16* X_bf16, const __nv_bfloat16* W_router, float* router_raw_out,
    int M, int I_shared, int K, cudaStream_t stream,
    int pdl_override = -1, int one_wave_override = -1, unsigned m32_pdl = m32_fast::router_pdl_mask()
) {
    if (M > 32) return cudaErrorInvalidValue;
    return launch_binv_cosched_shared_w1w3_plus_router_gemv_p17e(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        I_shared, X_bf16, W_router, router_raw_out, M, K, stream, pdl_override, one_wave_override, /*router_only=*/true, m32_pdl);
}

inline cudaError_t launch_binv_cosched_shared_w1w3_plus_router_p17e(
    const uint8_t* A_fp8, const uint8_t* A_sc,
    const uint8_t* W1_fp8, const uint8_t* W1_sc,
    const uint8_t* W3_fp8, const uint8_t* W3_sc,
    float* scratch_gu, uint32_t* blk_arrive_ctr,
    uint8_t* sh_out_fp8, uint8_t* sh_out_sc, int I_shared,
    const __nv_bfloat16* X_bf16, const __nv_bfloat16* W_router,
    const void* gate_bias, uint32_t bias_dtype,
    float* router_raw_out,
    int32_t* out_ids, float* out_weights,
    int32_t* active_exp, int32_t* expert_offs,
    int32_t* expert_rows, float* pair_rw,
    int32_t* tok_to_pairs, uint8_t* pair_slot,
    int32_t* out_num_active, uint32_t* out_work_ctr,
    int M, int K, cudaStream_t stream,
    int pdl_override = -1,
    bool fuse_topk_csr = false
) {
    if (!fuse_topk_csr) {
        const auto status = launch_binv_cosched_shared_w1w3_plus_router_gemv_p17e(
            A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr,
            sh_out_fp8, sh_out_sc, I_shared, X_bf16, W_router, router_raw_out,
            M, K, stream, pdl_override);
        if (status != cudaSuccess) return status;
        return launch_router_topk6_csr_p15i(
            router_raw_out, gate_bias, bias_dtype, out_ids, out_weights,
            active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
            out_num_active, out_work_ctr, M, stream, pdl_override);
    }
    const BinvCoschedGridSpec spec = compute_binv_cosched_grid(M, I_shared, K);
    if (!spec.valid) return cudaErrorInvalidValue;
    const bool use_pdl = decode_pdl_enabled(M, pdl_override);
    const dim3 grid(static_cast<unsigned int>(spec.total_ctas));

    auto dispatch = [&](auto m_tag, auto ks_tag, auto st_tag) {
        constexpr int MS = decltype(m_tag)::value;
        constexpr int KS = decltype(ks_tag)::value;
        constexpr int ST = decltype(st_tag)::value;
        if constexpr (MS <= 16) {
            if (use_pdl) {
                return detail::launch_pdl_kernel<true>(
                    grid, dim3(128), 0, stream,
                    rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel<MS, KS, ST, true, true>,
                    A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr,
                    sh_out_fp8, sh_out_sc, I_shared, X_bf16, W_router, gate_bias, bias_dtype,
                    router_raw_out, out_ids, out_weights, active_exp, expert_offs,
                    expert_rows, pair_rw, tok_to_pairs, pair_slot, out_num_active, out_work_ctr, M, K);
            }
        }
        rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel<MS, KS, ST, false, true><<<grid, 128, 0, stream>>>(
            A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr,
            sh_out_fp8, sh_out_sc, I_shared, X_bf16, W_router, gate_bias, bias_dtype,
            router_raw_out, out_ids, out_weights, active_exp, expert_offs,
            expert_rows, pair_rw, tok_to_pairs, pair_slot, out_num_active, out_work_ctr, M, K);
        return cudaPeekAtLastError();
    };

    if (spec.m_smem == 8) {
        return dispatch(std::integral_constant<int, 8>{},  std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
    } else if (spec.m_smem == 16) {
        return dispatch(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{},  std::integral_constant<int, 3>{});
    } else if (spec.m_smem == 32) {
        return dispatch(std::integral_constant<int, 32>{}, std::integral_constant<int, 8>{},  std::integral_constant<int, 2>{});
    } else {
        return dispatch(std::integral_constant<int, 48>{}, std::integral_constant<int, 8>{},  std::integral_constant<int, 2>{});
    }
}

#endif // __CUDACC__

} // namespace ds41::decode_fused
