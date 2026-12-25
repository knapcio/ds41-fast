#pragma once
// ============================================================================
// ds41_prefill_w1w3_pipe.cuh - persistent, job-pipelined 96x192 W1/W3
//
//   One CTA per SM drains the P43A queue through a shared-memory ring of
//   four K64 stages (activation rows + W1 and W3 weight panels).
//     12 consumer warps (152 regs): MMA, then the epilogue from registers.
//      3 loader warps   (56 regs): round-robin over the stages, each with up
//        to two loads outstanding, so every free stage is being filled. P24D
//        has one K128 stage in flight, and waits for it.
//      1 scout warp     (56 regs): claims the next tile, resolves its rows,
//        and streams all scales in K512 runs up to four runs ahead. It also
//        pulls each run's rows into L2. Loaders and consumers never wait for
//        a scalar global load.
//   Sixteen warps exactly: a 17th would put five on one sub-core and shrink
//   the 512-register-per-lane pool that setmaxnreg redistributes.
//   The ring runs across tile boundaries: the next tile loads during the
//   current tile's epilogue, and no CTA-wide barrier is left.
//
//   Runs the joint W1/W3 pass of the paired 32K prefill. The CTAs hold every
//   SM until the queue is empty. With the default decoupled W2 TX no other GPU
//   work of the pair overlaps the pass: all four MoE all-gathers have finished.
//   With DS41_W2_DECOUPLED_TX=0 the TX reservation of band 0 may be queued
//   early on the comm stream; it then runs right after the pass. W2 needs it
//   no sooner.
//
//   DS41_PREFILL_W1W3_PIPE_SINGLE (default 1) also runs it on one Mode 4 chunk
//   of 14,336 to 16,384 rows. Coupled Mode 4 reserves band 0 on the comm stream
//   right after W1/W3, so the caller makes the comm stream wait for the end of
//   the pass and no high-priority kernel is ever queued behind it.
//
//   DS41_TP2_PREFILL_PIPE runs it on the expert waves of one and two nodes (SLOTS below).
//
//   InterWidth is the expert width of a rank: 576 (three N panels per M tile),
//   768 (four), or 1152 (six). Only the panel count and the output strides depend on it.
//
//   Arithmetic is P24D's: the same ascending K32 MMA chain per output, the
//   same exact-1214 SwiGLU, UE8M0 amax and E4M3 pack, and the same output
//   addresses. Only the schedule changes.
// ============================================================================

#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w1w3_tiled.cuh"

namespace ds41::prefill_w1w3_p24d {

// DS41_PREFILL_W1W3_PIPE: on by default. Unset, empty or "1" = on, anything else keeps P24D.
inline bool parse_w1w3_pipe(const char* v) noexcept { return !v || v[0] == '\0' || std::strcmp(v, "1") == 0; }

inline bool env_w1w3_pipe() noexcept {
    static const bool on = parse_w1w3_pipe(std::getenv("DS41_PREFILL_W1W3_PIPE"));
    return on;
}

// Takes the unsized P43A queue only. The queue's last slot holds the ticket,
// so it must stay free. Without a configured kernel (ready) or the K64 maps of
// the layer the caller keeps P24D.
inline constexpr bool use_w1w3_pipe(int m, bool p43a, bool sized, bool ready, bool maps, int cap, int num_sms,
                                    int inter = 576) noexcept {
    return p43a && !sized && ready && maps && num_sms > 0 && ds41::prefill_moe::has_tile_kernels(inter) &&
           cap > compute_max_work_items(m, inter);
}

// DS41_PREFILL_W1W3_PIPE_SINGLE: on by default since v0.15.0. Unset, empty or "1" = on, anything else
// keeps P24D for single chunks. It needs DS41_PREFILL_W1W3_PIPE=1 as well, which configures the kernel
// and builds the maps.
inline bool parse_w1w3_pipe_single(const char* v) noexcept { return !v || v[0] == '\0' || std::strcmp(v, "1") == 0; }

inline bool env_w1w3_pipe_single() noexcept {
    static const bool on = parse_w1w3_pipe_single(std::getenv("DS41_PREFILL_W1W3_PIPE_SINGLE"));
    return on;
}

// Silicon-verified crossover on GB10 across BOTH CUDA 13.5 and CUDA 13.0:
// P24D is faster on prose through 12,288 rows under CUDA 13.5, while W1W3_PIPE
// wins cleanly on both code and prose from 14,336 rows upward (15,463 and 16,384).
// Measured at width 576. Width 768 uses the same limit until it has been timed.
inline constexpr int kPipeSingleMinRows = 14336;

// One chunk: scanned = the packed A/B scan has already written the P43A queue.
inline constexpr bool use_w1w3_pipe_single(bool enabled, int m, bool scanned, bool p43a, bool sized, bool ready,
                                           bool maps, int cap, int num_sms, int inter = 576) noexcept {
    return enabled && scanned && m >= kPipeSingleMinRows && use_w1w3_pipe(m, p43a, sized, ready, maps, cap, num_sms, inter);
}

// Packed rows of one chunk: A holds [0, ma), B holds [ma, m). The last two parts are empty.
inline ds41::paired_32k::AgSplit4 single_chunk_split(const uint8_t* a, const uint8_t* b, int ma, int m, int stride) noexcept {
    return {{a, b, b, b}, {ma, m, m}, stride};
}

} // namespace ds41::prefill_w1w3_p24d

#ifdef __CUDACC__
namespace ds41::prefill_w1w3_p24d {

inline constexpr int kPipeK = 64;
inline constexpr int kPipeSteps = 5120 / kPipeK;    // K64 steps per tile
inline constexpr int kPipeStages = 4;
inline constexpr int kPipeRunSteps = 8;             // one scale run = K512
inline constexpr int kPipeRunRing = 4;
inline constexpr int kPipeRuns = kPipeSteps / kPipeRunSteps;
inline constexpr int kPipeLoaders = 3;
inline constexpr int kPipeThreads = 512;
// Registers per lane. A sub-core runs warps i, i + 4, ...: three consumers and
// one producer, and its register file holds 512. setmaxnreg hangs beyond that.
inline constexpr int kPipeConsumerRegs = 152;
inline constexpr int kPipeProducerRegs = 56;
static_assert(3 * kPipeConsumerRegs + kPipeProducerRegs <= 512);

struct PipeJob {
    int e;        // expert id, -1 = queue drained
    int n0;       // first intermediate column
    int pair0;    // first (token, expert) pair of the tile
    int rows;     // valid rows, 1..96
    int flags;    // kPipe* below
    const uint8_t* blob[2];   // W1 and W3 scale codes of the expert
};

inline constexpr int kPipeKeepW = 1;   // weights stay in L2 for sibling tiles
inline constexpr int kPipeKeepX = 2;   // activations stay in L2 for the next N panel
inline constexpr int kPipeFirst = 4;   // first tile of its expert
inline constexpr int kPipePacked = 8;  // SLOTS: the scale rows of the slot are packed

struct alignas(128) SmemW1W3Pipe {
    struct Stage {
        uint4 a[96 * 4];          // 6 KiB, K64 per row
        uint4 b1[192 * 2];        // 6 KiB
        uint4 b3[192 * 2];        // 6 KiB
    } st[kPipeStages];            // 72 KiB
    uint64_t full[kPipeStages], empty[kPipeStages];
    uint64_t job_full[2], job_empty[2];
    uint64_t run_full[kPipeRunRing], run_empty[kPipeRunRing];
    uint4    xsc[kPipeRunRing][96];       // activation scales, 16 K32 blocks
    uint32_t code[kPipeRunRing][384];     // W1 then W3 rows: two-bit scale codes
    uint32_t sfb[kPipeStages][192];       // W1 | W3 << 16, two UE8M0 bytes each
    uint32_t src[2][384];                 // code offset | mode << 20 | base << 24
    const uint8_t* xptr[2][96];           // packed activation row, nullptr = padding
    float    rw[2][96];
    PipeJob  job[2];
};
struct SmemW1W3PipeSlots : SmemW1W3Pipe {
    uint8_t  run_base[kPipeRunRing][384]; // raw slots: base of the codes of each run, W1 then W3 rows
};
static_assert(sizeof(SmemW1W3PipeSlots) <= 99 * 1024, "exceeds GB10 shared memory");
template <bool SLOTS>
using PipeSmem = std::conditional_t<SLOTS, SmemW1W3PipeSlots, SmemW1W3Pipe>;

namespace detail {

__device__ __forceinline__ void pipe_prefetch(const void* p) {
    asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p));
}

__device__ __forceinline__ bool pipe_poll(uint64_t* mbar, uint32_t parity) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    uint32_t ok;
    asm volatile("{\n.reg .pred P1;\nmbarrier.test_wait.parity.acquire.cta.shared::cta.b64 P1, [%1], %2;\n"
                 "selp.u32 %0, 1, 0, P1;\n}\n" : "=r"(ok) : "r"(a), "r"(parity) : "memory");
    return __all_sync(0xFFFFFFFFu, ok);
}

template <class T> __device__ __forceinline__ const T* pipe_ldp(const T* const* p) {
    return reinterpret_cast<const T*>(__ldg(reinterpret_cast<const unsigned long long*>(p)));
}

// Insert a zero above each of the low 16 bits: one-bit codes as two-bit codes.
__device__ __forceinline__ uint32_t pipe_widen(uint32_t v) {
    v &= 0xFFFFu;
    v = (v | (v << 8)) & 0x00FF00FFu;
    v = (v | (v << 4)) & 0x0F0F0F0Fu;
    v = (v | (v << 2)) & 0x33333333u;
    return (v | (v << 1)) & 0x55555555u;
}

// Two UE8M0 bytes of K64 step ks from its run's code word. base + code never
// exceeds 255 for a code the encoder emits, so the bytes cannot carry.
__device__ __forceinline__ uint32_t pipe_scale(uint32_t src, uint32_t word, int ks) {
    const uint32_t v = word >> ((ks & 7) * 4);
    return (src >> 24) * 0x0101u + ((v & 3u) | ((v & 0xCu) << 6));
}

// Raw slots: base of a run whose scales are not in its codes, if the code word is not 0. Codes above base 0xFF are always 0.
inline constexpr uint32_t kPipeNoCodes = 0xFFu;

// 16 raw scales as two-bit codes above their minimum, as in a packed row. kPipeNoCodes if they span more than 3.
__device__ __forceinline__ uint32_t pipe_pack_run(const uint4& v, uint32_t& base) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    uint32_t lo = 255u, hi = 0u, code = 0u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t x = (w[i >> 2] >> ((i & 3) * 8)) & 0xFFu;
        lo = min(lo, x);
        hi = max(hi, x);
    }
    base = kPipeNoCodes;
    if (hi - lo > ds41::tp2::kPackedScaleMaxSpan) return 1u;
    base = lo;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t d = w[i] - lo * 0x01010101u; // every byte >= lo: no borrow
        code |= ((d | (d >> 6) | (d >> 12) | (d >> 18)) & 0xFFu) << (8 * i);
    }
    return code;
}

// Raw rows (span > 3, about one in 10^5): the two bytes themselves.
__device__ __noinline__ uint32_t pipe_raw_scale(const uint8_t* blob, uint32_t src, int ks) {
    const uint8_t* p = blob + (src & 0xFFFFFu) + ks * 2;
    return static_cast<uint32_t>(__ldg(p)) | (static_cast<uint32_t>(__ldg(p + 1)) << 8);
}

} // namespace detail

// SLOTS: one wave of the expert offload (W <= 2), as EXPERT_WAVE in the P24D kernels. The maps were rewritten in place.
// w1_s_ptrs and w3_s_ptrs hold the tagged S1 and S3 tables of expert slots, the *_ptrs and *_o_ptrs are not used. The
// activations are plain rows: FP8 behind ag4.ptr[0], UE8M0 behind x_scale.
template <int InterWidth = 576, bool SLOTS = false>
__global__ __launch_bounds__(kPipeThreads, 1)
void rt_prefill_moe_w1w3_pipe_kernel(
    const CUtensorMap* __restrict__ w1_maps,        // per expert: box (32 B, 96), SWIZZLE_32B
    const CUtensorMap* __restrict__ w3_maps,
    ds41::paired_32k::AgSplit4 ag4,                 // packed rows: FP8 [5120], then UE8M0 [160]
    const int32_t* __restrict__ expert_rows,
    const float*   __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_experts,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ w1_s_ptrs,
    const uint32_t* const* __restrict__ w1_o_ptrs,
    const uint8_t* const* __restrict__ w3_s_ptrs,
    const uint32_t* const* __restrict__ w3_o_ptrs,
    uint8_t* __restrict__ act_fp8,
    uint8_t* __restrict__ act_scale,
    const P24dWorkItem* __restrict__ work_items,
    const int32_t* __restrict__ d_num_work,
    uint32_t* __restrict__ ticket,
    const uint8_t* __restrict__ x_scale = nullptr
) {
    using namespace ds41::prefill_tma;
    constexpr int M_TILE = 96, N_TILE = 192, H = 5120, I_dim = InterWidth, NS = kPipeStages;
    static_assert(ds41::prefill_moe::has_tile_kernel_inst(I_dim) && I_dim % N_TILE == 0);
    // The N panels of an M tile share its rows, so each panel prefetches its part of them.
    constexpr int NT = I_dim / N_TILE, kPfRows = M_TILE / NT;
    constexpr uint32_t kTxBytes = 2u * N_TILE * (kPipeK / 2);
    constexpr auto kSlot = ds41::tp::make_offload_blob_offsets(I_dim);
    if constexpr (SLOTS) {
        constexpr auto kPackedSlot = ds41::tp::compact_slot_layout(I_dim);
        static_assert(kPackedSlot.off_w1 == kSlot.off_w1 && kPackedSlot.off_w3 == kSlot.off_w3 &&
                      kPackedSlot.off_s1 == kSlot.off_s1, "one distance from S1 to the weights in both forms");
        static_assert(kSlot.off_s1 % 16 == 0 && kSlot.off_s3 % 16 == 0 && H / 32 % 16 == 0, "raw runs are read as uint4");
        static_assert(kPackedSlot.off_w2 - kPackedSlot.off_s1 < (1u << 20) && I_dim * (H / 32) < (1 << 20), "20-bit offsets in src");
    }
    const int tid = static_cast<int>(threadIdx.x);

    extern __shared__ __align__(128) uint8_t sm_raw[];
    auto& sm = *reinterpret_cast<PipeSmem<SLOTS>*>(sm_raw);
    if (tid == 0) {
        for (int s = 0; s < NS; ++s) {
            tma_mbar_init(&sm.full[s], 33u);   // 32 loader lanes + the TMA transaction
            tma_mbar_init(&sm.empty[s], 384u);
        }
        for (int s = 0; s < 2; ++s) {
            tma_mbar_init(&sm.job_full[s], 32u);
            tma_mbar_init(&sm.job_empty[s], 384u + 32u * kPipeLoaders);
        }
        for (int s = 0; s < kPipeRunRing; ++s) {
            tma_mbar_init(&sm.run_full[s], 32u);
            tma_mbar_init(&sm.run_empty[s], 384u + 32u * kPipeLoaders);
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncthreads();

    const int lane = tid & 31;
    // Scout and loaders share warpgroup 3, and every warp of a warpgroup must
    // execute the same setmaxnreg instruction. So it stays ahead of their split.
    if (tid >= 384) detail::p24d_setmaxnreg_dec<kPipeProducerRegs>();
    if (tid >= 384 + 32 * kPipeLoaders) {
        // ------------------------------- scout -------------------------------
        uint32_t runs = 0u;
        #pragma unroll 1
        for (uint32_t jn = 0;; ++jn) {
            const int s = jn & 1u;
            if (jn >= 2u) tma_mbar_wait(&sm.job_empty[s], ((jn >> 1) - 1u) & 1u);
            PipeJob& j = sm.job[s];
            if (lane == 0) {
                const uint32_t wid = atomicAdd(ticket, 1u);
                int e = -1;
                if (wid < static_cast<uint32_t>(__ldg(d_num_work))) {
                    const uint2 it = __ldg(reinterpret_cast<const uint2*>(work_items) + wid);
                    const int m_off = static_cast<int>(it.x) & ~3, ei = static_cast<int>(it.y & 0xFFFFu);
                    const int b = __ldg(expert_offs + ei), cnt = __ldg(expert_offs + ei + 1) - b;
                    j.n0 = static_cast<int>(it.y >> 16) * N_TILE;
                    j.pair0 = b + m_off;
                    j.rows = min(M_TILE, cnt - m_off);
                    j.flags = (cnt > M_TILE ? kPipeKeepW : 0) | (j.n0 + N_TILE < I_dim ? kPipeKeepX : 0) |
                              (m_off == 0 ? kPipeFirst : 0);
                    e = __ldg(active_experts + ei);
                    j.blob[0] = detail::pipe_ldp(w1_s_ptrs + e);
                    j.blob[1] = detail::pipe_ldp(w3_s_ptrs + e);
                    if constexpr (SLOTS) { // no prefetch: the loaders must acquire rewritten maps first
                        if (ds41::tp2::slot_ref_is_compact(j.blob[0])) j.flags |= kPipePacked;
                        j.blob[0] = ds41::tp2::slot_ref_address(j.blob[0]);
                        j.blob[1] = ds41::tp2::slot_ref_address(j.blob[1]);
                    } else {
                        ds41::prefill_moe_tma::p18c_prefetch_tmap(w1_maps + e);
                        ds41::prefill_moe_tma::p18c_prefetch_tmap(w3_maps + e);
                    }
                }
                j.e = e;
            }
            __syncwarp();
            const int e = j.e, n0 = j.n0;
            if (e >= 0) {
                #pragma unroll 1
                for (int r = lane; r < M_TILE; r += 32) {
                    const bool in = r < j.rows;
                    sm.rw[s][r] = in ? __ldg(pair_rw + j.pair0 + r) : 0.0f;
                    sm.xptr[s][r] = in ? ag4.resolve(__ldg(expert_rows + j.pair0 + r)) : nullptr;
                }
                #pragma unroll 1
                for (int c = lane; c < 384; c += 32) {
                    const bool b3 = c >= N_TILE;
                    const uint8_t* blob = j.blob[b3];
                    if constexpr (SLOTS) {
                        const uint32_t row = n0 + (b3 ? c - N_TILE : c);
                        if (j.flags & kPipePacked) {
                            const auto r = ds41::tp2::open_packed_scale_row(blob, row, H / 32,
                                                                            blob + ds41::tp2::s13_to_wide_rows(I_dim, !b3));
                            const auto o = static_cast<uint32_t>(r.row - blob);
                            sm.src[s][c] = r.mode == ds41::tp2::kScaleRowRaw ? o : (o + 2u) | (r.mode << 20) | (r.base << 24);
                        } else {
                            sm.src[s][c] = row * (H / 32);
                        }
                        continue;
                    }
                    const uint32_t o = __ldg(detail::pipe_ldp((b3 ? w3_o_ptrs : w1_o_ptrs) + e) + n0 + (b3 ? c - N_TILE : c));
                    const uint32_t mode = __ldg(blob + o);
                    sm.src[s][c] = (o + (mode ? 2u : 1u)) | (mode << 20) | (static_cast<uint32_t>(__ldg(blob + o + 1)) << 24);
                }
            }
            __syncwarp();
            detail::p24d_mbar_arrive(&sm.job_full[s]);
            if (e < 0) return;
            const uint64_t ef = detail::p24d_evict_first_pol();
            const uint8_t* const x_pf = (kPfRows >= 32 || lane < kPfRows) ? sm.xptr[s][lane * NT + n0 / N_TILE] : nullptr;
            const bool first = j.flags & kPipeFirst, raw_slot = SLOTS && !(j.flags & kPipePacked);
            #pragma unroll 1
            for (int w = 0; w < kPipeRuns; ++w, ++runs) {
                const uint32_t q = runs % kPipeRunRing, use = runs / kPipeRunRing;
                if (use) tma_mbar_wait(&sm.run_empty[q], (use - 1u) & 1u);
                // Pull this run's rows into L2 in whole lines. The loaders'
                // 64-byte and 32-byte slices would reach DRAM one by one.
                if (x_pf) {
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) detail::pipe_prefetch(x_pf + w * 512 + l * 128);
                }
                if (first) {
                    const size_t at = static_cast<size_t>(n0 + lane) * (H / 2) + w * 256;
                    const uint8_t* w1 = (SLOTS ? j.blob[0] - kSlot.off_s1 + kSlot.off_w1 : detail::pipe_ldp(w1_ptrs + e)) + at;
                    const uint8_t* w3 = (SLOTS ? j.blob[0] - kSlot.off_s1 + kSlot.off_w3 : detail::pipe_ldp(w3_ptrs + e)) + at;
                    #pragma unroll 1
                    for (int i = 0; i < 6; ++i) {
                        detail::pipe_prefetch(w1 + i * 32 * (H / 2)); detail::pipe_prefetch(w1 + i * 32 * (H / 2) + 128);
                        detail::pipe_prefetch(w3 + i * 32 * (H / 2)); detail::pipe_prefetch(w3 + i * 32 * (H / 2) + 128);
                    }
                }
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int r = lane + i * 32;
                    const uint8_t* const xp = sm.xptr[s][r];
                    if (xp) {
                        const uint8_t* const xs = SLOTS ? x_scale + (xp - ag4.ptr[0]) / 32 : xp + H;
                        ds41::prefill_moe_tma::p18c_cp_async_16b_pol(&sm.xsc[q][r], xs + w * 16, ef);
                    } else {
                        sm.xsc[q][r] = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                    }
                }
                ds41::prefill_moe_tma::p18c_cp_async_commit();
                if constexpr (SLOTS) if (raw_slot) {
                    #pragma unroll 1
                    for (int c0 = lane; c0 < 384; c0 += 96) {
                        uint4 v[3];
                        #pragma unroll
                        for (int i = 0; i < 3; ++i) {
                            const int c = c0 + i * 32;
                            v[i] = __ldg(reinterpret_cast<const uint4*>(j.blob[c >= N_TILE] + sm.src[s][c]) + w);
                        }
                        #pragma unroll
                        for (int i = 0; i < 3; ++i) {
                            uint32_t base;
                            sm.code[q][c0 + i * 32] = detail::pipe_pack_run(v[i], base);
                            sm.run_base[q][c0 + i * 32] = static_cast<uint8_t>(base);
                        }
                    }
                }
                #pragma unroll 1
                for (int c0 = raw_slot ? 384 : lane; c0 < 384; c0 += 192) {
                    const uint8_t* blob = j.blob[c0 >= N_TILE];
                    uint32_t lo[6], hi[6];
                    #pragma unroll
                    for (int i = 0; i < 6; ++i) {
                        const uint32_t v = sm.src[s][c0 + i * 32], mode = (v >> 20) & 3u;
                        const uintptr_t a = reinterpret_cast<uintptr_t>(blob) + (v & 0xFFFFFu) + (static_cast<uint32_t>(w) << mode);
                        const auto* p = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
                        // A run has 1 << mode code bytes. Read the second word only if they
                        // reach it: it may lie past the end of the blob.
                        lo[i] = __ldg(p);
                        hi[i] = __ldg(p + (static_cast<uint32_t>(a & 3u) + (1u << mode) > 4u));
                    }
                    const uint32_t b0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(blob));
                    #pragma unroll
                    for (int i = 0; i < 6; ++i) {
                        const uint32_t v = sm.src[s][c0 + i * 32], mode = (v >> 20) & 3u;
                        const uint32_t sh = ((b0 + (v & 0xFFFFFu) + (static_cast<uint32_t>(w) << mode)) & 3u) * 8u;
                        const uint32_t word = static_cast<uint32_t>(((static_cast<uint64_t>(hi[i]) << 32) | lo[i]) >> sh);
                        sm.code[q][c0 + i * 32] = mode == 1u ? detail::pipe_widen(word) : word;
                    }
                }
                ds41::prefill_moe_tma::p18c_cp_async_wait0();
                detail::p24d_mbar_arrive(&sm.run_full[q]);
            }
        }
    }
    if (tid >= 384) {
        // ------------------------------ loaders ------------------------------
        const uint64_t ef = detail::p24d_evict_first_pol(), el = detail::p24d_evict_last_pol();
        const uint32_t first = static_cast<uint32_t>(tid - 384) >> 5;
        // Global K64 steps: next to issue and oldest not yet published.
        uint32_t gi = first, ga = first, jn = 0u;
        int ks = static_cast<int>(first);
        uint32_t run = ~0u;
        bool fresh = true, drained = false;
        #pragma unroll 1
        for (;;) {
            bool issue = false;
            if (!drained && gi - ga < 2u * kPipeLoaders) {
                if (fresh) {
                    // Published while the previous tile was computed, and
                    // never waits for a stage this warp still holds back.
                    tma_mbar_wait(&sm.job_full[jn & 1u], (jn >> 1) & 1u);
                    fresh = false;
                    drained = sm.job[jn & 1u].e < 0;
                    if constexpr (SLOTS) {
                        if (!drained && lane == 0) { // this lane issues the tensor copies
                            detail::p24d_acquire_tmap(w1_maps + sm.job[jn & 1u].e);
                            detail::p24d_acquire_tmap(w3_maps + sm.job[jn & 1u].e);
                        }
                    }
                }
                if (!drained) {
                    const uint32_t use = gi / NS;
                    issue = use == 0u || detail::pipe_poll(&sm.empty[gi % NS], (use - 1u) & 1u);
                    if (!issue && gi == ga) {
                        tma_mbar_wait(&sm.empty[gi % NS], (use - 1u) & 1u);
                        issue = true;
                    }
                }
            }
            if (issue) {
                const uint32_t st = gi % NS;
                auto& stage = sm.st[st];
                const int s = jn & 1u;
                const PipeJob& j = sm.job[s];
                const int e = j.e;
                if (lane == 0) {
                    const uint64_t w_pol = (j.flags & kPipeKeepW) ? el : ef;
                    const int x = ks * (kPipeK / 2), y = j.n0;
                    tma_mbar_arrive_expect_tx(&sm.full[st], kTxBytes);
                    tma_load_2d_hint(&stage.b1[0],      w1_maps + e, x, y,      &sm.full[st], w_pol);
                    tma_load_2d_hint(&stage.b1[96 * 2], w1_maps + e, x, y + 96, &sm.full[st], w_pol);
                    tma_load_2d_hint(&stage.b3[0],      w3_maps + e, x, y,      &sm.full[st], w_pol);
                    tma_load_2d_hint(&stage.b3[96 * 2], w3_maps + e, x, y + 96, &sm.full[st], w_pol);
                }
                const uint64_t x_pol = (j.flags & kPipeKeepX) ? el : ef;
                #pragma unroll 4
                for (int i = 0; i < 12; ++i) {
                    const int u = lane + i * 32, r = u >> 2, c = u & 3;
                    const uint8_t* const xp = sm.xptr[s][r];
                    if (xp)
                        ds41::prefill_moe_tma::p18c_cp_async_16b_pol(
                            &stage.a[r * 4 + (c ^ ((r >> 1) & 3))], xp + ks * kPipeK + c * 16, x_pol);
                }
                ds41::prefill_moe_tma::p18c_cp_async_commit();
                // Every loader meets every run at least twice.
                if (gi / kPipeRunSteps != run) {
                    if (run != ~0u) detail::p24d_mbar_arrive(&sm.run_empty[run % kPipeRunRing]);
                    run = gi / kPipeRunSteps;
                    tma_mbar_wait(&sm.run_full[run % kPipeRunRing], (run / kPipeRunRing) & 1u);
                }
                const uint32_t* code = sm.code[run % kPipeRunRing];
                const bool raw_slot = SLOTS && !(j.flags & kPipePacked);
                if constexpr (SLOTS) if (raw_slot) {
                    const uint8_t* const base = sm.run_base[run % kPipeRunRing];
                    #pragma unroll 2
                    for (int c = lane; c < N_TILE; c += 32) {
                        const uint32_t b1 = base[c], b3 = base[N_TILE + c], w1 = code[c], w3 = code[N_TILE + c];
                        uint32_t s1 = detail::pipe_scale(b1 << 24, w1, ks), s3 = detail::pipe_scale(b3 << 24, w3, ks);
                        if (b1 == detail::kPipeNoCodes && w1 != 0u) s1 = detail::pipe_raw_scale(j.blob[0], sm.src[s][c], ks);
                        if (b3 == detail::kPipeNoCodes && w3 != 0u) s3 = detail::pipe_raw_scale(j.blob[1], sm.src[s][N_TILE + c], ks);
                        sm.sfb[st][c] = s1 | (s3 << 16);
                    }
                }
                #pragma unroll 2
                for (int c = raw_slot ? N_TILE : lane; c < N_TILE; c += 32) {
                    const uint32_t c1 = sm.src[s][c], c3 = sm.src[s][N_TILE + c];
                    uint32_t s1 = detail::pipe_scale(c1, code[c], ks), s3 = detail::pipe_scale(c3, code[N_TILE + c], ks);
                    if (((c1 >> 20) & 3u) == 0u) s1 = detail::pipe_raw_scale(j.blob[0], c1, ks);
                    if (((c3 >> 20) & 3u) == 0u) s3 = detail::pipe_raw_scale(j.blob[1], c3, ks);
                    sm.sfb[st][c] = s1 | (s3 << 16);
                }
                gi += kPipeLoaders;
                ks += kPipeLoaders;
                if (ks >= kPipeSteps) {
                    ks -= kPipeSteps;
                    ++jn;
                    fresh = true;
                    detail::p24d_mbar_arrive(&sm.job_empty[s]);   // xptr and src are only read above
                }
            } else {
                if (gi == ga) return;
                if (gi - ga == kPipeLoaders) ds41::prefill_moe_tma::p18c_cp_async_wait0();
                else asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                detail::p24d_mbar_arrive(&sm.full[ga % NS]);
                ga += kPipeLoaders;
            }
        }
    }

    // -------------------------------- consumers --------------------------------
    detail::p24d_setmaxnreg_inc<kPipeConsumerRegs>();
    const int warp_id = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = (warp_id / 6) * 48, wn = (warp_id % 6) * 32;
    // Byte offsets inside a stage. The swizzles only flip one address bit
    // between the two K32 blocks, and not at all between fragments.
    const int a_lane_r = lane & 15;
    const uint32_t a_off0 = (wm + a_lane_r) * 64 + (((lane >> 4) ^ ((a_lane_r >> 1) & 3)) * 16);
    const uint32_t b_off0 = static_cast<uint32_t>(offsetof(SmemW1W3Pipe::Stage, b1)) + (wn + g) * 32 + ((g >> 2) & 1) * 16 + t * 2;
    const int sa = wm + g + ((t & 1) ? 8 : 0), sb = wn + g;
    uint32_t step = 0u;
    #pragma unroll 1
    for (uint32_t jn = 0;; ++jn) {
        const int slot = jn & 1u;
        tma_mbar_wait(&sm.job_full[slot], (jn >> 1) & 1u);
        if (sm.job[slot].e < 0) return;
        const int m_sub_act = min(3, max(0, (sm.job[slot].rows - wm + 15) >> 4));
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
        for (int ks = 0; ks < kPipeSteps; ++ks, ++step) {
            const uint32_t st = step % NS, run = step / kPipeRunSteps, q = run % kPipeRunRing;
            if ((ks & (kPipeRunSteps - 1)) == 0) tma_mbar_wait(&sm.run_full[q], (run / kPipeRunRing) & 1u);
            tma_mbar_wait(&sm.full[st], (step / NS) & 1u);
            if (m_sub_act > 0) {
                const uint8_t* stage = reinterpret_cast<const uint8_t*>(&sm.st[st]);
                const uint16_t* xs = reinterpret_cast<const uint16_t*>(&sm.xsc[q][sa]) + (ks & (kPipeRunSteps - 1));
                const uint32_t sfa[3] = {xs[0], xs[16 * 8], xs[32 * 8]};
                uint32_t sfb1[4], sfb3[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    sfb1[ni] = sm.sfb[st][sb + ni * 8];
                    sfb3[ni] = sfb1[ni] >> 16;
                }
                auto compute_kb = [&](auto kb_tag, auto sub_tag) {
                    constexpr int kb = decltype(kb_tag)::value, SUB = decltype(sub_tag)::value;
                    const uint8_t* pa = stage + (a_off0 ^ (kb * 32u));
                    const uint8_t* pb = stage + (b_off0 ^ (kb * 16u));
                    uint32_t a[SUB][4];
                    #pragma unroll
                    for (int mi = 0; mi < SUB; ++mi)
                        detail::p24d_ldmatrix_x4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], pa + mi * 1024);
                    auto load_b = [&](int off, uint32_t& b0, uint32_t& b1) {
                        const uint32_t lo = *reinterpret_cast<const uint16_t*>(pb + off);
                        const uint32_t hi = *reinterpret_cast<const uint16_t*>(pb + off + 8);
                        const uint32_t pk = __byte_perm(lo, hi, 0x5410u);
                        ds41::prefill_moe_tma::p18c_expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                    };
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        uint32_t b0, b1;
                        load_b(ni * 256, b0, b1);
                        #pragma unroll
                        for (int mi = 0; mi < SUB; ++mi)
                            ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb>(
                                g0[mi][ni], g1[mi][ni], g2[mi][ni], g3[mi][ni],
                                a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1, sfa[mi], sfb1[ni]);
                        load_b(ni * 256 + N_TILE * 32, b0, b1);
                        #pragma unroll
                        for (int mi = 0; mi < SUB; ++mi)
                            ds41::prefill_moe_tma::p18c_mma_m16n8k32_e4m3_e2m1_bid<kb>(
                                u0[mi][ni], u1[mi][ni], u2[mi][ni], u3[mi][ni],
                                a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1, sfa[mi], sfb3[ni]);
                    }
                };
                auto run = [&](auto sub) {
                    compute_kb(std::integral_constant<int, 0>{}, sub);
                    compute_kb(std::integral_constant<int, 1>{}, sub);
                };
                if (m_sub_act == 3) run(std::integral_constant<int, 3>{});
                else if (m_sub_act == 2) run(std::integral_constant<int, 2>{});
                else run(std::integral_constant<int, 1>{});
            }
            detail::p24d_mbar_arrive(&sm.empty[st]);
            if ((ks & (kPipeRunSteps - 1)) == kPipeRunSteps - 1) detail::p24d_mbar_arrive(&sm.run_empty[q]);
        }

        // Epilogue from registers; the slot is released once it is done.
        const int rows = sm.job[slot].rows, pair0 = sm.job[slot].pair0, n0 = sm.job[slot].n0;
        const uint64_t ef = detail::p24d_evict_first_pol();
        #pragma unroll
        for (int mi = 0; mi < 3; ++mi) if (mi < m_sub_act) {
            uint32_t pk[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = wm + mi * 16 + g + h * 8;
                const float rw = r < rows ? sm.rw[slot][r] : 0.0f;
                const auto& ga = h ? g2 : g0; const auto& gb = h ? g3 : g1;
                const auto& ua = h ? u2 : u0; const auto& ub = h ? u3 : u1;
                float v[8], am = 0.0f;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    v[ni * 2 + 0] = ds41::prefill_moe_tma::p18c_exact1214_swiglu_rw(ga[mi][ni], ua[mi][ni], rw);
                    v[ni * 2 + 1] = ds41::prefill_moe_tma::p18c_exact1214_swiglu_rw(gb[mi][ni], ub[mi][ni], rw);
                    am = fmaxf(am, fmaxf(fabsf(v[ni * 2 + 0]), fabsf(v[ni * 2 + 1])));
                }
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                const uint8_t sc = detail::p24d_ue8m0_from_amax_fp8(am);
                const float inv  = detail::p24d_ue8m0_to_inv_float(sc);
                #pragma unroll
                for (int q = 0; q < 2; ++q)
                    pk[h][q] = static_cast<uint32_t>(detail::p24d_pack_e4m3x2(v[q * 4 + 0] * inv, v[q * 4 + 1] * inv)) |
                               (static_cast<uint32_t>(detail::p24d_pack_e4m3x2(v[q * 4 + 2] * inv, v[q * 4 + 3] * inv)) << 16);
                if (t == 0 && r < rows)
                    ds41::prefill_moe_tma::p18c_st_u8_pol(
                        act_scale + static_cast<size_t>(pair0 + r) * static_cast<size_t>(I_dim >> 5) + ((n0 + wn) >> 5), sc, ef);
            }
            // pk[h][q]: row g + 8h, columns {16q + 2t, 16q + 8 + 2t}. Transpose
            // inside the quad so lane t owns the 16-byte half (h, q) = (t>>1, t&1).
            const uint32_t own[4] = {pk[0][0], pk[0][1], pk[1][0], pk[1][1]};
            uint32_t col[4];
            #pragma unroll
            for (int x = 0; x < 4; ++x) {
                const int want = t ^ x;
                const uint32_t send = (want & 2) ? ((want & 1) ? own[3] : own[2]) : ((want & 1) ? own[1] : own[0]);
                col[x] = x ? __shfl_xor_sync(0xFFFFFFFFu, send, x) : send;
            }
            // col[x] came from lane t ^ x. Restore lane order.
            const uint32_t c0 = (t & 2) ? ((t & 1) ? col[3] : col[2]) : ((t & 1) ? col[1] : col[0]);
            const uint32_t c1 = (t & 2) ? ((t & 1) ? col[2] : col[3]) : ((t & 1) ? col[0] : col[1]);
            const uint32_t c2 = (t & 2) ? ((t & 1) ? col[1] : col[0]) : ((t & 1) ? col[3] : col[2]);
            const uint32_t c3 = (t & 2) ? ((t & 1) ? col[0] : col[1]) : ((t & 1) ? col[2] : col[3]);
            const int r = wm + mi * 16 + g + (t >> 1) * 8;
            if (r < rows) {
                const uint4 o = make_uint4(__byte_perm(c0, c1, 0x5410u), __byte_perm(c2, c3, 0x5410u),
                                           __byte_perm(c0, c1, 0x7632u), __byte_perm(c2, c3, 0x7632u));
                detail::p24d_st_u4_pol(reinterpret_cast<uint4*>(
                    act_fp8 + static_cast<size_t>(pair0 + r) * static_cast<size_t>(I_dim) + n0 + wn + (t & 1) * 16), o, ef);
            }
        }
        detail::p24d_mbar_arrive(&sm.job_empty[slot]);
    }
}

// The kernel of a width may only be launched after this returned cudaSuccess for that width.
inline cudaError_t init_prefill_w1w3_pipe_kernel_attributes(int inter = 576) noexcept {
    return ds41::prefill_moe::with_tile_width_all(inter, [&](auto w) {
        constexpr int I = decltype(w)::value;
        if constexpr (ds41::tp::has_compact_slots(I)) {
            const cudaError_t e = cudaFuncSetAttribute(rt_prefill_moe_w1w3_pipe_kernel<I, true>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(PipeSmem<true>));
            if (e != cudaSuccess) return e;
        }
        return cudaFuncSetAttribute(rt_prefill_moe_w1w3_pipe_kernel<I>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    sizeof(PipeSmem<false>));
    });
}

// Same queue, inputs and outputs as launch_prefill_moe_w1w3_p24d_4way with a
// ready P43A queue of width I_rank. The caller has checked use_w1w3_pipe(). With `slots_x_scale`, the UE8M0 rows of the
// activations, it runs one wave of expert slots (SLOTS).
inline cudaError_t launch_prefill_moe_w1w3_pipe(
    const ds41::paired_32k::AgSplit4& ag4, const int32_t* expert_rows, const float* pair_rw,
    const int32_t* expert_offs, const int32_t* active_experts,
    void* d_work_items_buf, const int32_t* d_num_work, int work_cap,
    const uint8_t* const* w1_ptrs, const uint8_t* const* w3_ptrs,
    const uint8_t* const* w1_s_ptrs, const uint32_t* const* w1_o_ptrs,
    const uint8_t* const* w3_s_ptrs, const uint32_t* const* w3_o_ptrs,
    const void* d_w1_pipe_tmaps, const void* d_w3_pipe_tmaps,
    uint8_t* act_fp8, uint8_t* act_scale, int I_rank, int num_sms, cudaStream_t stream, const uint8_t* slots_x_scale = nullptr
) noexcept {
    if (!ds41::prefill_moe::has_tile_kernel_inst(I_rank)) return cudaErrorInvalidValue;
    auto* items = static_cast<P24dWorkItem*>(d_work_items_buf);
    auto* ticket = reinterpret_cast<uint32_t*>(items + work_cap - 1);
    const cudaError_t err = cudaMemsetAsync(ticket, 0, sizeof(uint32_t), stream);
    if (err != cudaSuccess) return err;
    ds41::prefill_moe::with_tile_width_all(I_rank, [&](auto w) {
        constexpr int I = decltype(w)::value;
        const auto launch = [&](auto slots) {
            constexpr bool S = decltype(slots)::value;
            rt_prefill_moe_w1w3_pipe_kernel<I, S><<<num_sms, kPipeThreads, sizeof(PipeSmem<S>), stream>>>(
                static_cast<const CUtensorMap*>(d_w1_pipe_tmaps), static_cast<const CUtensorMap*>(d_w3_pipe_tmaps),
                ag4, expert_rows, pair_rw, expert_offs, active_experts,
                w1_ptrs, w3_ptrs, w1_s_ptrs, w1_o_ptrs, w3_s_ptrs, w3_o_ptrs, act_fp8, act_scale, items, d_num_work, ticket,
                slots_x_scale);
        };
        if constexpr (ds41::tp::has_compact_slots(I)) {
            if (slots_x_scale) return launch(std::true_type{});
        }
        launch(std::false_type{});
    });
    return cudaGetLastError();
}

} // namespace ds41::prefill_w1w3_p24d
#endif // __CUDACC__
