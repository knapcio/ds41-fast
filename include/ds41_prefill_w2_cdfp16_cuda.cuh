#pragma once
// ============================================================================
// include/ds41_prefill_w2_cdfp16_cuda.cuh — Pass 16L GPU Kernels & Workspace for
//   Strict 0-ULP Piggyback Certified Direct-MR CDFP-16 W2 ReduceScatter
//
// Zero `cudaStreamSynchronize`, zero runtime `cudaMalloc`, 100% `comm_stream_`
// async-safe, strictly 0-ULP bit-exact across ALL IEEE-754 FP32 inputs!
// ============================================================================

#include "ds41_cdfp16_rs.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"
#include "ds41_pp_profile.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <vector>
#include <cstddef>
#include <cstdint>

namespace ds41::prefill_p16l::cuda {

// Slot 5 is the only difference from raw P24A. One warp writes 256
// consecutive floats (8 exponent groups), always after the last FP32 add.
template<bool Compressed>
struct BandTx {
    size_t stride, codes_bytes;
    uint16_t *res, *extra;

    __device__ __forceinline__ void store(float* base, int peer, size_t q, size_t off,
                                          int lane, float4 lo, float4 hi) const {
        auto* payload = reinterpret_cast<uint8_t*>(base) + peer * stride + kP16lHeaderBytes;
        if constexpr (!Compressed) {
            auto* dst = reinterpret_cast<float4*>(payload) + off / 4;
            __stcg(dst + lane, lo);
            __stcg(dst + lane + 32, hi);
        } else {
            auto encode = [&](float4 v, int i) {
                const uint32_t bits[] = {__float_as_uint(v.x), __float_as_uint(v.y),
                                         __float_as_uint(v.z), __float_as_uint(v.w)};
                uint32_t em = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t e = (bits[j] >> 23) & 255u;
                    if (e != 255u) em = max(em, e);
                }
                #pragma unroll
                for (int d = 1; d <= 4; d *= 2)
                    em = max(em, __shfl_xor_sync(0xffffffffu, em, d));
                const size_t idx = peer * q + off + 4 * i;
                uint16_t c[4], r[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    c[j] = cdfp16::encode_elem(bits[j], uint8_t(em));
                    uint16_t x;
                    if (cdfp16::encode_tagged_res16(bits[j], c[j], r[j], x)) extra[idx + j] = x;
                }
                auto pack = [](const uint16_t* a) {
                    return make_uint2(a[0] | (uint32_t(a[1]) << 16), a[2] | (uint32_t(a[3]) << 16));
                };
                __stcg(reinterpret_cast<uint2*>(payload) + off / 4 + i, pack(c));
                __stcg(reinterpret_cast<uint2*>(res + idx), pack(r));
                uint32_t word = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    word |= __shfl_sync(0xffffffffu, em, 8 * j) << (8 * j);
                return word;
            };
            const uint32_t a = encode(lo, lane);
            const uint32_t b = encode(hi, lane + 32);
            if (!lane) __stcg(reinterpret_cast<uint2*>(payload + codes_bytes + off / 32), make_uint2(a, b));
        }
    }
};

// The runtime and engine enqueue on the same host thread. Bind profiling
// only around the synchronous enqueue callbacks, without changing their ABI.
struct BandProfile {
    enum Phase { Reserve, Certify, Tail, Repair, Pack, Drain, Wait, Count };
    struct Span { Phase phase; cudaEvent_t start, end; };
    std::vector<Span> spans;
    pp_prof::RangeProfiler& pp;
    int layer = 0;
    explicit BandProfile(pp_prof::RangeProfiler& profiler) : pp(profiler) {}
    ~BandProfile() {
        for (auto s : spans) {
            cudaEventDestroy(s.start);
            cudaEventDestroy(s.end);
        }
    }
    void report() const {
        if (spans.empty()) return;
        double ms[Count]{};
        for (auto s : spans) {
            float t;
            if (cudaEventElapsedTime(&t, s.start, s.end) == cudaSuccess) ms[s.phase] += t;
        }
        std::fprintf(stderr, "[ds41_pp_xray] CDFP16 comm ms reserve=%.3f certify=%.3f tail=%.3f "
                     "repair=%.3f pack=%.3f final_wait=%.3f other_rx_wait=%.3f\n",
                     ms[Reserve], ms[Certify], ms[Tail], ms[Repair], ms[Pack], ms[Drain], ms[Wait]);
    }
    static inline thread_local BandProfile* current = nullptr;
    struct Bind {
        BandProfile* saved = current;
        Bind(BandProfile& profile, int layer) { profile.layer = layer; current = &profile; }
        ~Bind() { current = saved; }
    };
    struct Timer {
        cudaStream_t stream;
        cudaEvent_t end = nullptr;
        Timer(Phase phase, cudaStream_t s) : stream(s) {
            if (phase == Count || !current || !current->pp.active()) return;
            cudaEvent_t start;
            if (cudaEventCreate(&start) != cudaSuccess) return;
            if (cudaEventCreate(&end) != cudaSuccess) { cudaEventDestroy(start); return; }
            current->spans.push_back({phase, start, end});
            cudaEventRecord(start, s);
        }
        ~Timer() { if (end) cudaEventRecord(end, stream); }
    };
};

inline constexpr int kP16lScanMaxBlocks = kScanStride;

inline void preload_p16l_direct_mr_kernels() noexcept;

// ============================================================================
// Pre-Allocated Single-Slab GPU HBM Workspace (~73 MiB @ cap_q_elems=1M)
//   Allocated once at startup when DS41_W2_DIRECT_MR_CDFP16=1 so prefill
//   never stalls on runtime cudaMalloc and all 4 ranks agree fail-closed!
// ============================================================================

struct P16lDirectMrWorkspace {
    void*     d_slab            = nullptr;
    size_t    slab_bytes        = 0u;
    size_t    cap_q_elems       = 0u;

    // 3 cyclic sender planes (b % 3): each [3 * cap_q_elems]
    uint16_t* d_res16[kP16lCyclicPlanes]{nullptr, nullptr, nullptr};
    uint16_t* d_extra16[kP16lCyclicPlanes]{nullptr, nullptr, nullptr};

    // 3 cyclic receiver uncertified stashes (b % 3):
    //   d_rx_c_stash[p]:  [3 * cap_q_elems]
    //   d_rx_em_stash[p]: [3 * (cap_q_elems / 32)]
    uint16_t* d_rx_c_stash[kP16lCyclicPlanes]{nullptr, nullptr, nullptr};
    uint8_t*  d_rx_em_stash[kP16lCyclicPlanes]{nullptr, nullptr, nullptr};

    // 3 cyclic self uncertified bitmaps (b % 3): each [cap_q_elems / 32] uint32_t
    uint32_t* d_self_bmap[kP16lCyclicPlanes]{nullptr, nullptr, nullptr};

    // Shared scratch on FIFO comm_stream_:
    uint32_t* d_uncert_idx      = nullptr; // [3 * cap_q_elems]
    uint32_t* d_scan_counts     = nullptr; // [3 * kP16lScanMaxBlocks]
    uint32_t* d_scan_offsets    = nullptr; // [3 * kP16lScanMaxBlocks]
    uint16_t* d_extra_tmp[3]{nullptr, nullptr, nullptr}; // [cap_q_elems] per peer for sparse ExtraEntry scatter

    // Device scalars (16 x uint32_t per peer):
    //   [0]: n_uncert (current compaction output)
    //   [1]: n_extra  (current peer pack count)
    //   [2]: extra_cursor (atomic append cursor for sparse ExtraEntry)
    //   [3..5]: rx_dense_flags[0..2]
    //   [6..8]: rx_patch_offset[0..2]
    //   [9..11]: rx_n_extra[0..2]
    //   [12]: rx_hdr_ok (1 if all 3 peer headers validated)
    uint32_t* d_scalars         = nullptr;

    bool ready() const noexcept { return d_slab != nullptr && cap_q_elems >= 256u; }

    void release() noexcept {
        if (d_slab) {
            (void)cudaFree(d_slab);
            d_slab = nullptr;
        }
        slab_bytes  = 0u;
        cap_q_elems = 0u;
        for (int p = 0; p < kP16lCyclicPlanes; ++p) {
            d_res16[p]       = nullptr;
            d_extra16[p]     = nullptr;
            d_rx_c_stash[p]  = nullptr;
            d_rx_em_stash[p] = nullptr;
            d_self_bmap[p]   = nullptr;
        }
        d_uncert_idx   = nullptr;
        d_scan_counts  = nullptr;
        d_scan_offsets = nullptr;
        for (int k = 0; k < 3; ++k) d_extra_tmp[k] = nullptr;
        d_scalars      = nullptr;
    }

    bool alloc(size_t max_q_elems) {
        release();
        if (max_q_elems < 256u) return false;
        max_q_elems = p16l_align_up(max_q_elems, 256u);

        constexpr size_t kAlign = 256u;
        auto bump = [](size_t& cur, size_t bytes) -> size_t {
            const size_t off = p16l_align_up(cur, kAlign);
            cur = off + bytes;
            return off;
        };

        const size_t nb32 = ds41::cdfp16::num_blocks(max_q_elems);
        size_t cur = 0u;
        size_t off_res16[kP16lCyclicPlanes]{};
        size_t off_extra16[kP16lCyclicPlanes]{};
        size_t off_rx_c[kP16lCyclicPlanes]{};
        size_t off_rx_em[kP16lCyclicPlanes]{};
        size_t off_bmap[kP16lCyclicPlanes]{};
        for (int p = 0; p < kP16lCyclicPlanes; ++p) {
            off_res16[p]   = bump(cur, 3u * max_q_elems * sizeof(uint16_t));
            off_extra16[p] = bump(cur, 3u * max_q_elems * sizeof(uint16_t));
            off_rx_c[p]    = bump(cur, 3u * max_q_elems * sizeof(uint16_t));
            off_rx_em[p]   = bump(cur, 3u * nb32 * sizeof(uint8_t));
            off_bmap[p]    = bump(cur, nb32 * sizeof(uint32_t));
        }
        const auto end = patch_offsets(kPatchPeers, max_q_elems);
        const size_t off_uncert_idx   = bump(cur, end.index * sizeof(uint32_t));
        const size_t off_scan_counts  = bump(cur, end.scan * sizeof(uint32_t));
        const size_t off_scan_offsets = bump(cur, end.scan * sizeof(uint32_t));
        size_t off_extra_tmp[3]{};
        for (int k = 0; k < 3; ++k) {
            off_extra_tmp[k] = bump(cur, max_q_elems * sizeof(uint16_t));
        }
        const size_t off_scalars = bump(cur, end.scalar * sizeof(uint32_t));

        const size_t total = p16l_align_up(cur, kAlign);
        void* raw = nullptr;
        if (cudaMalloc(&raw, total) != cudaSuccess || !raw) {
            return false;
        }
        auto* base  = static_cast<uint8_t*>(raw);
        d_slab      = raw;
        slab_bytes  = total;
        cap_q_elems = max_q_elems;
        for (int p = 0; p < kP16lCyclicPlanes; ++p) {
            d_res16[p]       = reinterpret_cast<uint16_t*>(base + off_res16[p]);
            d_extra16[p]     = reinterpret_cast<uint16_t*>(base + off_extra16[p]);
            d_rx_c_stash[p]  = reinterpret_cast<uint16_t*>(base + off_rx_c[p]);
            d_rx_em_stash[p] = base + off_rx_em[p];
            d_self_bmap[p]   = reinterpret_cast<uint32_t*>(base + off_bmap[p]);
        }
        d_uncert_idx   = reinterpret_cast<uint32_t*>(base + off_uncert_idx);
        d_scan_counts  = reinterpret_cast<uint32_t*>(base + off_scan_counts);
        d_scan_offsets = reinterpret_cast<uint32_t*>(base + off_scan_offsets);
        for (int k = 0; k < 3; ++k) {
            d_extra_tmp[k] = reinterpret_cast<uint16_t*>(base + off_extra_tmp[k]);
        }
        d_scalars = reinterpret_cast<uint32_t*>(base + off_scalars);
        preload_p16l_direct_mr_kernels();
        return true;
    }
};

// ============================================================================
// Device Helpers: Coherent Header Write/Read & Strided/Split-AB BF16 Store
// ============================================================================

__device__ __forceinline__ void p16l_write_hdr_cg(uint8_t* dst, const P16lPiggybackHeader& hdr) {
    const uint4* src4 = reinterpret_cast<const uint4*>(&hdr);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __stcg(dst4 + i, src4[i]);
    }
}

__device__ __forceinline__ P16lPiggybackHeader p16l_read_hdr_cv(const uint8_t* src) {
    P16lPiggybackHeader hdr{};
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    uint4* dst4 = reinterpret_cast<uint4*>(&hdr);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst4[i] = __ldcv(src4 + i);
    }
    return hdr;
}

__device__ __forceinline__ void p16l_store_bf16_strided(
    uint16_t* __restrict__ d_out_bf16,
    uint16_t* __restrict__ d_out_bf16_b,
    size_t idx,
    uint16_t bf16_bits,
    int dst_row_stride,
    int band_cols,
    int band_col_base,
    int split_ma_sp
) {
    if (dst_row_stride > 0 && band_cols > 0) {
        const size_t bc   = static_cast<size_t>(band_cols);
        const size_t row  = idx / bc;
        const size_t col  = idx - row * bc;
        const size_t gcol = static_cast<size_t>(band_col_base) + col;
        if (d_out_bf16_b != nullptr && split_ma_sp > 0 && static_cast<int>(row) >= split_ma_sp) {
            const size_t rb = row - static_cast<size_t>(split_ma_sp);
            d_out_bf16_b[rb * static_cast<size_t>(dst_row_stride) + gcol] = bf16_bits;
        } else {
            d_out_bf16[row * static_cast<size_t>(dst_row_stride) + gcol] = bf16_bits;
        }
    } else {
        d_out_bf16[idx] = bf16_bits;
    }
}

// ============================================================================
// 1. Reserve TX Slot + Odd-M Padding Zeroing + Band-0 Initial Header
// ============================================================================

static __global__ void p16l_reserve_tx_slot_kernel(
    ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    ds41::comm::GpuRingDevState* __restrict__ ds,
    uint32_t band_idx,
    uint32_t num_bands,
    uint64_t q_elems,
    uint64_t max_slice_bytes,
    uint64_t r1_codes_bytes,
    uint64_t curr_payload_bytes,
    uint32_t is_fp32,
    uint64_t pad_zero_start_elem,
    uint64_t pad_zero_count,
    float* __restrict__ d_local_q_f32,
    uint16_t* __restrict__ d_res16_plane,
    uint32_t max_spin_iters = 20000000u
) {
    if (blockIdx.x != 0 || threadIdx.x >= 32) return;
    if (!ds) return;
    const uint32_t di   = band_idx % ds41::comm::kGpuDirectRingSlots;
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);

    if (ds->fault_cached != 0u) {
        if (lane == 0u) {
            ds->direct_tx_slot[di].tx_base    = nullptr;
            ds->direct_tx_slot[di].self_rank  = ds->self_rank;
            ds->direct_tx_slot[di].slot_idx   = 0u;
            ds->direct_tx_slot[di].ok         = 0u;
            ds->direct_tx_slot[di].reserved0  = 0u;
            ds->direct_tx_slot[di].target_seq = 0ull;
        }
        return;
    }

    if (lane == 0u) ds41::comm::ds41_ring_ensure_ds_cfg(ctrl, ds);
    __syncwarp(0xFFFFFFFFu);

    const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
    const uint32_t sidx     = ds41::comm::ring_slot_index(next_seq, ds->initial_seq);
    ds41::comm::GpuDirectRingSlot* slot = &ctrl->slots[sidx];
    const bool ok = ds41::comm::ds41_ring_wait_send_credit_warp_device(
        ctrl, slot, ds, next_seq, max_spin_iters);
    uint8_t* const tx_u8 = ok ? ds->tx_buf[sidx] : nullptr;
    const uint32_t sr    = ds->self_rank;

    if (lane == 0u) {
        ds->fault_cached                  = ok ? 0u : 1u;
        ds->direct_tx_slot[di].tx_base    = reinterpret_cast<float*>(tx_u8);
        ds->direct_tx_slot[di].self_rank  = sr;
        ds->direct_tx_slot[di].slot_idx   = sidx;
        ds->direct_tx_slot[di].ok         = ok ? 1u : 0u;
        ds->direct_tx_slot[di].reserved0  = 0u;
        ds->direct_tx_slot[di].target_seq = next_seq;
    }
    if (!ok || !tx_u8) return;

    // Band 0 carries no bitmap and no patch -> publish its 128B header immediately!
    if (band_idx == 0u && lane == 0u) {
        P16lPiggybackHeader hdr{};
        hdr.magic              = kP16lVarSliceMagic;
        hdr.total_bytes        = static_cast<uint32_t>(kP16lHeaderBytes + curr_payload_bytes);
        hdr.flags              = (is_fp32 != 0u) ? kP16lFlagCurrFp32 : kP16lFlagNone;
        hdr.band_idx           = 0u;
        hdr.magic2             = kP16lHeaderMagic2;
        hdr.q_elems            = static_cast<uint32_t>(q_elems);
        hdr.curr_payload_bytes = static_cast<uint32_t>(curr_payload_bytes);
        hdr.num_bands          = num_bands;
        hdr.self_rank          = sr;
        for (int k = 0; k < 3; ++k) {
            p16l_write_hdr_cg(tx_u8 + static_cast<size_t>(k) * max_slice_bytes, hdr);
        }
    }

    // Zero Rank-3 padding rows when M % 4 != 0 (exact +0.0 -> 0-ULP bit-exact!).
    if (pad_zero_count > 0ull) {
        if (sr == 3u) {
            if (d_local_q_f32 != nullptr) {
                float* p = d_local_q_f32 + pad_zero_start_elem;
                for (uint64_t i = lane; i < pad_zero_count; i += 32ull) {
                    __stcg(p + i, 0.0f);
                }
            }
        } else {
            const int pk3 = ds41::comm::ring_peer_index(static_cast<int>(sr), 3);
            uint8_t* pay = tx_u8 + static_cast<size_t>(pk3) * max_slice_bytes + kP16lHeaderBytes;
            if (is_fp32 != 0u) {
                float* pf = reinterpret_cast<float*>(pay) + pad_zero_start_elem;
                for (uint64_t i = lane; i < pad_zero_count; i += 32ull) {
                    __stcg(pf + i, 0.0f);
                }
            } else {
                uint16_t* pc = reinterpret_cast<uint16_t*>(pay) + pad_zero_start_elem;
                uint8_t*  pe = pay + r1_codes_bytes + (pad_zero_start_elem >> 5);
                for (uint64_t i = lane; i < pad_zero_count; i += 32ull) {
                    __stcg(pc + i, kP16lCodePosZero);
                }
                const uint64_t blk_cnt = pad_zero_count >> 5;
                for (uint64_t b = lane; b < blk_cnt; b += 32ull) {
                    __stcg(pe + b, static_cast<uint8_t>(0u));
                }
                if (d_res16_plane != nullptr) {
                    uint16_t* pr = d_res16_plane + static_cast<size_t>(pk3) * q_elems + pad_zero_start_elem;
                    for (uint64_t i = lane; i < pad_zero_count; i += 32ull) {
                        pr[i] = 0u;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. Band `b < B-2`: Fused Certify + Reduce4 + Direct-to-Next-TX Bitmap Write
//    1 warp (32 lanes) = 1 CDFP-16 block (32 contiguous elements).
// ============================================================================

static __global__ void p16l_certify_reduce_direct_kernel(
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    const float* __restrict__ d_local_q_f32,
    uint16_t* __restrict__ d_out_bf16,
    uint16_t* __restrict__ d_out_bf16_b,
    uint32_t* __restrict__ d_self_bmap_cur,
    uint16_t* __restrict__ d_rx_c_stash_cur,   // [3 * q_elems]
    uint8_t* __restrict__ d_rx_em_stash_cur,   // [3 * nb32]
    uint32_t band_idx,
    uint64_t q_elems,
    uint64_t r1_codes_bytes,
    uint64_t max_slice_bytes,
    uint64_t nxt_bmap_off_in_slice,            // 0 if next band carries no bitmap
    uint64_t bmap_padded_words,                // bmap_bytes / 4 (128B aligned)
    int dst_row_stride,
    int band_cols,
    int band_col_base,
    int split_ma_sp
) {
    if (!ds || ds->fault_cached != 0u || q_elems == 0ull) return;
    const uint64_t seq  = ds->gpu_seq_counter;
    const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
    const int self_rank = static_cast<int>(ds->self_rank);

    const uint8_t* rx0 = ds->rx_buf[sidx][0] + kP16lHeaderBytes;
    const uint8_t* rx1 = ds->rx_buf[sidx][1] + kP16lHeaderBytes;
    const uint8_t* rx2 = ds->rx_buf[sidx][2] + kP16lHeaderBytes;
    const uint16_t* c0p = reinterpret_cast<const uint16_t*>(rx0);
    const uint16_t* c1p = reinterpret_cast<const uint16_t*>(rx1);
    const uint16_t* c2p = reinterpret_cast<const uint16_t*>(rx2);
    const uint8_t*  e0p = rx0 + r1_codes_bytes;
    const uint8_t*  e1p = rx1 + r1_codes_bytes;
    const uint8_t*  e2p = rx2 + r1_codes_bytes;

    uint8_t* nxt_tx_base = nullptr;
    if (nxt_bmap_off_in_slice > 0ull) {
        const uint32_t nxt_di = (band_idx + 1u) % ds41::comm::kGpuDirectRingSlots;
        if (ds->direct_tx_slot[nxt_di].ok != 0u) {
            nxt_tx_base = reinterpret_cast<uint8_t*>(ds->direct_tx_slot[nxt_di].tx_base);
        }
    }

    const uint64_t nb32        = q_elems >> 5;
    const uint64_t global_warp = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t total_warps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    const uint32_t lane        = static_cast<uint32_t>(threadIdx.x & 31);

    // Coalesce 32 exponents per peer, broadcasting one per iteration.
    uint32_t e0 = 0, e1 = 0, e2 = 0;
    for (uint64_t step = 0; ; ++step) {
        const uint64_t base = (global_warp + (step >> 5) * total_warps) * 32;
        const unsigned src = step & 31u;
        const uint64_t blk = base + src;
        if (blk >= nb32) break;
        if (!src && base + lane < nb32) {
            e0 = __ldcv(e0p + base + lane);
            e1 = __ldcv(e1p + base + lane);
            e2 = __ldcv(e2p + base + lane);
        }
        const unsigned em0 = __shfl_sync(0xffffffffu, e0, src);
        const unsigned em1 = __shfl_sync(0xffffffffu, e1, src);
        const unsigned em2 = __shfl_sync(0xffffffffu, e2, src);

        const uint64_t idx = (blk << 5) + lane;
        const float    xs  = d_local_q_f32[idx];
        const uint16_t c0  = __ldcv(c0p + idx);
        const uint16_t c1  = __ldcv(c1p + idx);
        const uint16_t c2  = __ldcv(c2p + idx);

        uint16_t bf = 0u;
        const bool cert = ds41::cdfp16::certify_elem_self_f32_3peer(
            self_rank, xs,
            c0, static_cast<uint8_t>(em0),
            c1, static_cast<uint8_t>(em1),
            c2, static_cast<uint8_t>(em2),
            bf);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, !cert);

        if (cert) {
            p16l_store_bf16_strided(
                d_out_bf16, d_out_bf16_b, idx, bf,
                dst_row_stride, band_cols, band_col_base, split_ma_sp);
        } else {
            d_rx_c_stash_cur[0ull * q_elems + idx] = c0;
            d_rx_c_stash_cur[1ull * q_elems + idx] = c1;
            d_rx_c_stash_cur[2ull * q_elems + idx] = c2;
        }
        if (lane == 0u) {
            if (mask != 0u) {
                d_rx_em_stash_cur[0ull * nb32 + blk] = static_cast<uint8_t>(em0);
                d_rx_em_stash_cur[1ull * nb32 + blk] = static_cast<uint8_t>(em1);
                d_rx_em_stash_cur[2ull * nb32 + blk] = static_cast<uint8_t>(em2);
            }
            d_self_bmap_cur[blk] = mask;
            if (nxt_tx_base != nullptr) {
                #pragma unroll
                for (int k = 0; k < 3; ++k) {
                    uint32_t* dst_bm = reinterpret_cast<uint32_t*>(
                        nxt_tx_base + static_cast<size_t>(k) * max_slice_bytes + nxt_bmap_off_in_slice);
                    __stcg(dst_bm + blk, mask);
                }
            }
        }
    }

    // Zero any 128B alignment tail words of next TX bitmap for deterministic wire bytes.
    if (nxt_tx_base != nullptr && bmap_padded_words > nb32 && blockIdx.x == 0 && threadIdx.x < 32) {
        for (uint64_t w = nb32 + lane; w < bmap_padded_words; w += 32ull) {
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                uint32_t* dst_bm = reinterpret_cast<uint32_t*>(
                    nxt_tx_base + static_cast<size_t>(k) * max_slice_bytes + nxt_bmap_off_in_slice);
                __stcg(dst_bm + w, 0u);
            }
        }
    }
}

// ============================================================================
// 3. Band `b >= B-2`: Exact FP32 Tail Band Direct Reduce -> Strided/Split-AB BF16
// ============================================================================

static __global__ void p16l_reduce_fp32_tail_direct_kernel(
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    const float* __restrict__ d_local_q_f32,
    __nv_bfloat16* __restrict__ d_out_bf16,
    __nv_bfloat16* __restrict__ d_out_bf16_b,
    uint64_t q_elems,
    int dst_row_stride,
    int band_cols,
    int band_col_base,
    int split_ma_sp
) {
    if (!ds || ds->fault_cached != 0u || q_elems == 0ull) return;
    const uint64_t seq  = ds->gpu_seq_counter;
    const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
    const int self_rank = static_cast<int>(ds->self_rank);

    const float* r[4];
    r[self_rank] = d_local_q_f32;
    r[ds41::comm::ring_peer_rank(self_rank, 0)] =
        reinterpret_cast<const float*>(ds->rx_buf[sidx][0] + kP16lHeaderBytes);
    r[ds41::comm::ring_peer_rank(self_rank, 1)] =
        reinterpret_cast<const float*>(ds->rx_buf[sidx][1] + kP16lHeaderBytes);
    r[ds41::comm::ring_peer_rank(self_rank, 2)] =
        reinterpret_cast<const float*>(ds->rx_buf[sidx][2] + kP16lHeaderBytes);

    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t vec_n  = q_elems >> 2;

    const float4* __restrict__ r0v = reinterpret_cast<const float4*>(r[0]);
    const float4* __restrict__ r1v = reinterpret_cast<const float4*>(r[1]);
    const float4* __restrict__ r2v = reinterpret_cast<const float4*>(r[2]);
    const float4* __restrict__ r3v = reinterpret_cast<const float4*>(r[3]);

    const bool strided = (dst_row_stride > 0 && band_cols > 0);
    if (!strided) {
        uint2* __restrict__ d2 = reinterpret_cast<uint2*>(d_out_bf16);
        for (uint64_t i = tid; i < vec_n; i += stride) {
            const float4 v0 = __ldcv(r0v + i);
            const float4 v1 = __ldcv(r1v + i);
            const float4 v2 = __ldcv(r2v + i);
            const float4 v3 = __ldcv(r3v + i);
            const float s0 = __fadd_rn(__fadd_rn(v0.x, v1.x), __fadd_rn(v2.x, v3.x));
            const float s1 = __fadd_rn(__fadd_rn(v0.y, v1.y), __fadd_rn(v2.y, v3.y));
            const float s2 = __fadd_rn(__fadd_rn(v0.z, v1.z), __fadd_rn(v2.z, v3.z));
            const float s3 = __fadd_rn(__fadd_rn(v0.w, v1.w), __fadd_rn(v2.w, v3.w));
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0, s1);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(s2, s3);
            uint2 pack{};
            pack.x = *reinterpret_cast<const unsigned int*>(&b01);
            pack.y = *reinterpret_cast<const unsigned int*>(&b23);
            d2[i] = pack;
        }
    } else {
        const uint64_t band_v4 = static_cast<uint64_t>(band_cols >> 2);
        const uint64_t row_v4  = static_cast<uint64_t>(dst_row_stride >> 2);
        const uint64_t base_v4 = static_cast<uint64_t>(band_col_base >> 2);
        uint2* __restrict__ d2_a = reinterpret_cast<uint2*>(d_out_bf16);
        uint2* __restrict__ d2_b = reinterpret_cast<uint2*>(d_out_bf16_b);
        for (uint64_t i = tid; i < vec_n; i += stride) {
            const float4 v0 = __ldcv(r0v + i);
            const float4 v1 = __ldcv(r1v + i);
            const float4 v2 = __ldcv(r2v + i);
            const float4 v3 = __ldcv(r3v + i);
            const float s0 = __fadd_rn(__fadd_rn(v0.x, v1.x), __fadd_rn(v2.x, v3.x));
            const float s1 = __fadd_rn(__fadd_rn(v0.y, v1.y), __fadd_rn(v2.y, v3.y));
            const float s2 = __fadd_rn(__fadd_rn(v0.z, v1.z), __fadd_rn(v2.z, v3.z));
            const float s3 = __fadd_rn(__fadd_rn(v0.w, v1.w), __fadd_rn(v2.w, v3.w));
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0, s1);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(s2, s3);
            uint2 pack{};
            pack.x = *reinterpret_cast<const unsigned int*>(&b01);
            pack.y = *reinterpret_cast<const unsigned int*>(&b23);
            const uint64_t row = i / band_v4;
            const uint64_t col = i - row * band_v4;
            if (d2_b != nullptr && split_ma_sp > 0 && static_cast<int>(row) >= split_ma_sp) {
                const uint64_t rb = row - static_cast<uint64_t>(split_ma_sp);
                d2_b[rb * row_v4 + base_v4 + col] = pack;
            } else {
                d2_a[row * row_v4 + base_v4 + col] = pack;
            }
        }
    }
}

// ============================================================================
// 4. Deterministic Parallel Bitmap -> Ascending Uncertified Index Compaction
//    (Works on BOTH HBM `d_self_bmap` AND coherent RX `rx_buf + bmap_offset`!)
// ============================================================================

static __global__ void p16l_bmap_count_kernel(
    ds41::comm::GpuRingDevState* __restrict__ ds,
    const uint32_t* __restrict__ d_bmap_direct, // non-null for self_bmap; null -> read from rx_buf[sidx][peer_k]
    uint32_t expected_rx_band,
    uint64_t max_slice_bytes,
    uint64_t n_words,
    uint32_t* __restrict__ d_block_counts
) {
    const uint32_t b = blockIdx.x;
    const uint32_t n_blk = gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    const int peer_k = blockIdx.y;
    d_block_counts += patch_offsets(peer_k, 0).scan;
    const uint32_t* bmap = d_bmap_direct;
    __shared__ const uint32_t* s_bmap;
    if (tid == 0u) {
        if (bmap == nullptr && ds != nullptr && ds->fault_cached == 0u) {
            const uint64_t seq = ds->gpu_seq_counter;
            const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
            const uint8_t* rx = ds->rx_buf[sidx][peer_k];
            const P16lPiggybackHeader hdr = p16l_read_hdr_cv(rx);
            const bool valid =
                (hdr.magic == kP16lVarSliceMagic) &&
                (hdr.magic2 == kP16lHeaderMagic2) &&
                (hdr.band_idx == expected_rx_band) &&
                ((hdr.flags & kP16lFlagHasBmap) != 0u) &&
                (static_cast<uint64_t>(hdr.bmap_offset) + static_cast<uint64_t>(hdr.bmap_bytes) <= max_slice_bytes) &&
                (static_cast<uint64_t>(hdr.bmap_bytes) >= n_words * sizeof(uint32_t));
            if (valid) {
                bmap = reinterpret_cast<const uint32_t*>(rx + hdr.bmap_offset);
            } else {
                ds->fault_cached = 1u;
            }
        }
        s_bmap = bmap;
    }
    __syncthreads();
    bmap = s_bmap;

    if (bmap == nullptr) {
        if (tid == 0u) d_block_counts[b] = 0u;
        return;
    }

    const uint64_t w_per_blk = (n_words + n_blk - 1ull) / n_blk;
    const uint64_t w0 = static_cast<uint64_t>(b) * w_per_blk;
    const uint64_t w1 = min(w0 + w_per_blk, n_words);
    const bool use_cv = (d_bmap_direct == nullptr);

    uint32_t sum = 0u;
    for (uint64_t w = w0 + tid; w < w1; w += blockDim.x) {
        const uint32_t m = use_cv ? __ldcv(bmap + w) : bmap[w];
        sum += static_cast<uint32_t>(__popc(m));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    }
    __shared__ uint32_t s_warp[8];
    if (lane == 0u) s_warp[warp] = sum;
    __syncthreads();
    if (warp == 0u) {
        uint32_t v = (lane < 8u) ? s_warp[lane] : 0u;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0u) d_block_counts[b] = v;
    }
}

static __global__ void p16l_scan_counts_and_reset_scalars_kernel(
    const uint32_t* __restrict__ d_counts,
    int n_blocks,
    uint32_t* __restrict__ d_offsets,
    uint32_t* __restrict__ d_scalars // [0]=total, [1]=0, [2]=0
) {
    const auto offsets = patch_offsets(blockIdx.y, 0);
    d_counts += offsets.scan;
    d_offsets += offsets.scan;
    d_scalars += offsets.scalar;
    const int tid = threadIdx.x;
    __shared__ uint32_t s_val[kP16lScanMaxBlocks];
    uint32_t v = (tid < n_blocks) ? d_counts[tid] : 0u;
    s_val[tid] = v;
    __syncthreads();
    for (int step = 1; step < kP16lScanMaxBlocks; step <<= 1) {
        uint32_t add = (tid >= step) ? s_val[tid - step] : 0u;
        __syncthreads();
        s_val[tid] += add;
        __syncthreads();
    }
    if (tid < n_blocks) {
        d_offsets[tid] = s_val[tid] - v;
    }
    if (tid == 0) {
        d_scalars[0] = (n_blocks > 0) ? s_val[n_blocks - 1] : 0u;
        d_scalars[1] = 0u; // reset n_extra
        d_scalars[2] = 0u; // reset extra_cursor
    }
}

static __global__ void p16l_bmap_compact_kernel(
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    const uint32_t* __restrict__ d_bmap_direct,
    uint64_t n_words,
    const uint32_t* __restrict__ d_block_offsets,
    uint32_t* __restrict__ d_uncert_idx
) {
    const uint32_t b     = blockIdx.x;
    const uint32_t n_blk = gridDim.x;
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t warp  = tid >> 5;

    const int peer_k = blockIdx.y;
    // All plans have q_elems divisible by 256, with no partial bitmap word.
    const auto offsets = patch_offsets(peer_k, n_words * 32);
    d_block_offsets += offsets.scan;
    d_uncert_idx += offsets.index;
    const uint32_t* bmap = d_bmap_direct;
    __shared__ const uint32_t* s_bmap;
    if (tid == 0u) {
        if (bmap == nullptr && ds != nullptr && ds->fault_cached == 0u) {
            const uint64_t seq = ds->gpu_seq_counter;
            const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
            const uint8_t* rx = ds->rx_buf[sidx][peer_k];
            const P16lPiggybackHeader hdr = p16l_read_hdr_cv(rx);
            bmap = reinterpret_cast<const uint32_t*>(rx + hdr.bmap_offset);
        }
        s_bmap = bmap;
    }
    __syncthreads();
    bmap = s_bmap;
    if (bmap == nullptr) return;

    const uint64_t w_per_blk = (n_words + n_blk - 1ull) / n_blk;
    const uint64_t w0 = static_cast<uint64_t>(b) * w_per_blk;
    const uint64_t w1 = min(w0 + w_per_blk, n_words);
    const bool use_cv = (d_bmap_direct == nullptr);

    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_blk_cursor;
    if (tid == 0u) s_blk_cursor = d_block_offsets[b];
    __syncthreads();

    for (uint64_t chunk_w = w0; chunk_w < w1; chunk_w += blockDim.x) {
        const uint64_t w = chunk_w + tid;
        const uint32_t m = (w < w1) ? (use_cv ? __ldcv(bmap + w) : bmap[w]) : 0u;
        const uint32_t c = static_cast<uint32_t>(__popc(m));

        // Warp-level exclusive prefix sum of c
        uint32_t wp = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wp, off);
            if (lane >= static_cast<uint32_t>(off)) wp += up;
        }
        const uint32_t in_warp_off = wp - c;
        if (lane == 31u) s_warp_tot[warp] = wp;
        __syncthreads();

        uint32_t warp_base = 0u;
        uint32_t chunk_tot = 0u;
        #pragma unroll
        for (uint32_t ww = 0u; ww < 8u; ++ww) {
            if (ww < warp) warp_base += s_warp_tot[ww];
            chunk_tot += s_warp_tot[ww];
        }
        const uint32_t base_out = s_blk_cursor + warp_base + in_warp_off;
        if (m != 0u) {
            uint32_t rem = m;
            uint32_t pos = base_out;
            const uint32_t elem_base = static_cast<uint32_t>(w << 5);
            while (rem != 0u) {
                const uint32_t tz = static_cast<uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                d_uncert_idx[pos++] = elem_base + tz;
                rem &= (rem - 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) s_blk_cursor += chunk_tot;
        __syncthreads();
    }
}

// ============================================================================
// 5. Pack Next-Band Piggyback Header & Patch Directly into Next Reserved TX Slot
// ============================================================================

// Used for Exchange `b = 1` (carries Band 0 bitmap, NO patch yet).
static __global__ void p16l_write_next_hdr_nopatch_kernel(
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint32_t nxt_band_idx,
    uint32_t num_bands,
    uint64_t q_elems,
    uint64_t max_slice_bytes,
    uint64_t nxt_curr_bytes,
    uint64_t nxt_bmap_bytes,
    uint32_t nxt_is_fp32,
    uint32_t nxt_has_bmap
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (!ds || ds->fault_cached != 0u) return;
    const uint32_t nxt_di = nxt_band_idx % ds41::comm::kGpuDirectRingSlots;
    if (ds->direct_tx_slot[nxt_di].ok == 0u || ds->direct_tx_slot[nxt_di].tx_base == nullptr) return;
    uint8_t* tx_base = reinterpret_cast<uint8_t*>(ds->direct_tx_slot[nxt_di].tx_base);

    const uint64_t bmap_off = (nxt_has_bmap != 0u) ? (kP16lHeaderBytes + nxt_curr_bytes) : 0ull;
    const uint64_t bmap_len = (nxt_has_bmap != 0u) ? nxt_bmap_bytes : 0ull;
    P16lPiggybackHeader hdr{};
    hdr.magic              = kP16lVarSliceMagic;
    hdr.total_bytes        = static_cast<uint32_t>(kP16lHeaderBytes + nxt_curr_bytes + bmap_len);
    hdr.flags              = ((nxt_is_fp32 != 0u) ? kP16lFlagCurrFp32 : 0u) |
                             ((nxt_has_bmap != 0u) ? kP16lFlagHasBmap : 0u);
    hdr.band_idx           = nxt_band_idx;
    hdr.magic2             = kP16lHeaderMagic2;
    hdr.q_elems            = static_cast<uint32_t>(q_elems);
    hdr.curr_payload_bytes = static_cast<uint32_t>(nxt_curr_bytes);
    hdr.bmap_offset        = static_cast<uint32_t>(bmap_off);
    hdr.bmap_bytes         = static_cast<uint32_t>(bmap_len);
    hdr.num_bands          = num_bands;
    hdr.self_rank          = ds->self_rank;
    for (int k = 0; k < 3; ++k) {
        p16l_write_hdr_cg(tx_base + static_cast<size_t>(k) * max_slice_bytes, hdr);
    }
}

// Pass 1 of per-peer patch packing: copy `patch_r16[0..n_u-1]` into next TX slot & count `n_extra`.
static __global__ void p16l_pack_r16_count_extra_kernel(
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint32_t nxt_band_idx,
    uint64_t q_elems,
    uint64_t max_slice_bytes,
    uint64_t nxt_patch_off,
    const uint16_t* __restrict__ d_res16_prev_peer,
    const uint32_t* __restrict__ d_uncert_idx,
    uint32_t* __restrict__ d_scalars // [0]=n_uncert, [1]=n_extra (accumulated)
) {
    const int peer_k = blockIdx.y;
    const auto offsets = patch_offsets(peer_k, q_elems);
    d_res16_prev_peer += offsets.index;
    d_uncert_idx += offsets.index;
    d_scalars += offsets.scalar;
    if (!ds || ds->fault_cached != 0u) return;
    const uint32_t n_u = d_scalars[0];
    if (n_u == 0u) return;
    const uint32_t nxt_di = nxt_band_idx % ds41::comm::kGpuDirectRingSlots;
    if (ds->direct_tx_slot[nxt_di].ok == 0u || ds->direct_tx_slot[nxt_di].tx_base == nullptr) return;

    uint8_t* tx_dst = reinterpret_cast<uint8_t*>(ds->direct_tx_slot[nxt_di].tx_base)
                    + static_cast<size_t>(peer_k) * max_slice_bytes + nxt_patch_off;
    uint16_t* dst_r16 = reinterpret_cast<uint16_t*>(tx_dst);

    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t lane   = threadIdx.x & 31u;

    uint32_t local_ex = 0u;
    for (uint32_t u = tid; u < n_u; u += stride) {
        const uint32_t idx = d_uncert_idx[u];
        const uint16_t rv  = d_res16_prev_peer[idx];
        __stcg(dst_r16 + u, rv);
        if ((rv & 0x8000u) != 0u) ++local_ex;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_ex += __shfl_down_sync(0xFFFFFFFFu, local_ex, off);
    }
    if (lane == 0u && local_ex != 0u) {
        atomicAdd(d_scalars + 1, local_ex);
    }
}

// Pass 2 of per-peer patch packing: pack sparse OR dense extra16 + finalize 128B header!
static __global__ void p16l_pack_extra_and_hdr_kernel(
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint32_t nxt_band_idx,
    uint32_t num_bands,
    uint64_t q_elems,
    uint64_t max_slice_bytes,
    uint64_t nxt_curr_bytes,
    uint64_t nxt_bmap_bytes,
    uint32_t nxt_is_fp32,
    uint32_t nxt_has_bmap,
    const uint16_t* __restrict__ d_res16_prev_peer,
    const uint16_t* __restrict__ d_extra16_prev_peer,
    const uint32_t* __restrict__ d_uncert_idx,
    uint32_t* __restrict__ d_scalars // [0]=n_uncert, [1]=n_extra, [2]=extra_cursor
) {
    const int peer_k = blockIdx.y;
    const auto offsets = patch_offsets(peer_k, q_elems);
    d_res16_prev_peer += offsets.index;
    d_uncert_idx += offsets.index;
    d_scalars += offsets.scalar;
    d_extra16_prev_peer += offsets.index;
    if (!ds || ds->fault_cached != 0u) return;
    const uint32_t nxt_di = nxt_band_idx % ds41::comm::kGpuDirectRingSlots;
    if (ds->direct_tx_slot[nxt_di].ok == 0u || ds->direct_tx_slot[nxt_di].tx_base == nullptr) return;
    uint8_t* slice_base = reinterpret_cast<uint8_t*>(ds->direct_tx_slot[nxt_di].tx_base)
                        + static_cast<size_t>(peer_k) * max_slice_bytes;

    const uint32_t n_u  = d_scalars[0];
    const uint32_t n_ex = d_scalars[1];
    const bool dense = p16l_use_dense_extra(static_cast<size_t>(n_u), static_cast<size_t>(n_ex));

    const uint64_t bmap_off  = (nxt_has_bmap != 0u) ? (kP16lHeaderBytes + nxt_curr_bytes) : 0ull;
    const uint64_t bmap_len  = (nxt_has_bmap != 0u) ? nxt_bmap_bytes : 0ull;
    const uint64_t patch_off = kP16lHeaderBytes + nxt_curr_bytes + bmap_len;
    const uint64_t pat_bytes = p16l_patch_bytes(static_cast<size_t>(n_u), static_cast<size_t>(n_ex));

    if (n_u > 0u && n_ex > 0u) {
        uint8_t* ex_base = slice_base + patch_off + p16l_patch_r16_bytes(static_cast<size_t>(n_u));
        const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
        const uint32_t stride = gridDim.x * blockDim.x;
        if (dense) {
            uint16_t* dst_ex = reinterpret_cast<uint16_t*>(ex_base);
            for (uint32_t u = tid; u < n_u; u += stride) {
                const uint32_t idx = d_uncert_idx[u];
                __stcg(dst_ex + u, d_extra16_prev_peer[idx]);
            }
        } else {
            P16lExtraEntry* dst_sp = reinterpret_cast<P16lExtraEntry*>(ex_base);
            for (uint32_t u = tid; u < n_u; u += stride) {
                const uint32_t idx = d_uncert_idx[u];
                const uint16_t rv  = d_res16_prev_peer[idx];
                if ((rv & 0x8000u) != 0u) {
                    const uint32_t pos = atomicAdd(d_scalars + 2, 1u);
                    if (pos < n_ex) {
                        P16lExtraEntry e{u, d_extra16_prev_peer[idx], 0u};
                        __stcg(reinterpret_cast<uint2*>(dst_sp + pos),
                               *reinterpret_cast<const uint2*>(&e));
                    }
                }
            }
        }
    }

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        P16lPiggybackHeader hdr{};
        hdr.magic              = kP16lVarSliceMagic;
        hdr.total_bytes        = static_cast<uint32_t>(patch_off + pat_bytes);
        hdr.flags              = ((nxt_is_fp32 != 0u) ? kP16lFlagCurrFp32 : 0u) |
                                 ((nxt_has_bmap != 0u) ? kP16lFlagHasBmap : 0u) |
                                 kP16lFlagHasPatch |
                                 (dense ? kP16lFlagDenseExtra : 0u);
        hdr.band_idx           = nxt_band_idx;
        hdr.magic2             = kP16lHeaderMagic2;
        hdr.q_elems            = static_cast<uint32_t>(q_elems);
        hdr.curr_payload_bytes = static_cast<uint32_t>(nxt_curr_bytes);
        hdr.bmap_offset        = static_cast<uint32_t>(bmap_off);
        hdr.bmap_bytes         = static_cast<uint32_t>(bmap_len);
        hdr.patch_offset       = static_cast<uint32_t>(patch_off);
        hdr.patch_n_uncert     = n_u;
        hdr.patch_n_extra      = n_ex;
        hdr.patch_bytes        = static_cast<uint32_t>(pat_bytes);
        hdr.num_bands          = num_bands;
        hdr.self_rank          = ds->self_rank;
        p16l_write_hdr_cg(slice_base, hdr);
    }
}

// ============================================================================
// 6. Apply Band `b-2` Exact Tagged Patches Arriving in Exchange `b`
// ============================================================================

// Validate all 3 peer headers fail-closed & scatter sparse ExtraEntry into d_extra_tmp[0..2].
static __global__ void p16l_validate_and_scatter_sparse_extra_kernel(
    ds41::comm::GpuRingDevState* __restrict__ ds,
    uint32_t expected_rx_band,
    uint64_t max_slice_bytes,
    uint16_t* __restrict__ d_extra_tmp0,
    uint16_t* __restrict__ d_extra_tmp1,
    uint16_t* __restrict__ d_extra_tmp2,
    uint32_t* __restrict__ d_scalars // [0]=n_uncert, [3..5]=dense, [6..8]=patch_off, [9..11]=n_ex, [12]=ok
) {
    if (!ds || ds->fault_cached != 0u) {
        if (blockIdx.x == 0 && threadIdx.x == 0) d_scalars[12] = 0u;
        return;
    }
    const uint32_t k = blockIdx.x; // gridDim.x == 3
    if (k >= 3u) return;

    const uint64_t seq  = ds->gpu_seq_counter;
    const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
    const uint8_t* rx   = ds->rx_buf[sidx][k];
    const uint32_t n_u  = d_scalars[0];

    __shared__ P16lPiggybackHeader s_hdr;
    __shared__ uint32_t s_ok;
    if (threadIdx.x == 0) {
        s_hdr = p16l_read_hdr_cv(rx);
        const bool dense = (s_hdr.flags & kP16lFlagDenseExtra) != 0u;
        const size_t exp_pat_bytes = p16l_patch_bytes(static_cast<size_t>(n_u), static_cast<size_t>(s_hdr.patch_n_extra));
        const bool ok =
            (s_hdr.magic == kP16lVarSliceMagic) &&
            (s_hdr.magic2 == kP16lHeaderMagic2) &&
            (s_hdr.band_idx == expected_rx_band) &&
            ((s_hdr.flags & kP16lFlagHasPatch) != 0u) &&
            (s_hdr.patch_n_uncert == n_u) &&
            (s_hdr.patch_n_extra <= n_u) &&
            (static_cast<size_t>(s_hdr.patch_bytes) == exp_pat_bytes) &&
            (static_cast<uint64_t>(s_hdr.patch_offset) + static_cast<uint64_t>(s_hdr.patch_bytes) <= max_slice_bytes);
        s_ok = ok ? 1u : 0u;
        d_scalars[3u + k] = dense ? 1u : 0u;
        d_scalars[6u + k] = s_hdr.patch_offset;
        d_scalars[9u + k] = s_hdr.patch_n_extra;
        if (!ok) {
            ds->fault_cached = 1u;
            d_scalars[12] = 0u;
        }
    }
    __syncthreads();
    if (s_ok == 0u || n_u == 0u) return;

    const bool dense = (s_hdr.flags & kP16lFlagDenseExtra) != 0u;
    if (!dense && s_hdr.patch_n_extra > 0u) {
        const P16lExtraEntry* entries = reinterpret_cast<const P16lExtraEntry*>(
            rx + s_hdr.patch_offset + p16l_patch_r16_bytes(static_cast<size_t>(n_u)));
        uint16_t* dst = (k == 0u) ? d_extra_tmp0 : ((k == 1u) ? d_extra_tmp1 : d_extra_tmp2);
        for (uint32_t i = threadIdx.x; i < s_hdr.patch_n_extra; i += blockDim.x) {
            const uint2 raw2 = __ldcv(reinterpret_cast<const uint2*>(entries + i));
            P16lExtraEntry e{};
            *reinterpret_cast<uint2*>(&e) = raw2;
            if (e.u_idx < n_u) {
                dst[e.u_idx] = e.lo16;
            } else {
                ds->fault_cached = 1u;
                d_scalars[12] = 0u;
            }
        }
    }
}

static __global__ void p16l_apply_patch_reduce4_direct_kernel(
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    const float* __restrict__ d_local_q_old,
    const uint16_t* __restrict__ d_rx_c_stash_old,  // [3 * q_elems]
    const uint8_t* __restrict__ d_rx_em_stash_old,  // [3 * nb32]
    const uint32_t* __restrict__ d_uncert_idx,
    const uint16_t* __restrict__ d_extra_tmp0,
    const uint16_t* __restrict__ d_extra_tmp1,
    const uint16_t* __restrict__ d_extra_tmp2,
    const uint32_t* __restrict__ d_scalars,
    uint64_t q_elems,
    uint16_t* __restrict__ d_out_bf16,
    uint16_t* __restrict__ d_out_bf16_b,
    int dst_row_stride,
    int band_cols,
    int old_band_col_base,
    int split_ma_sp
) {
    if (!ds || ds->fault_cached != 0u || d_scalars[12] == 0u) return;
    const uint32_t n_u = d_scalars[0];
    if (n_u == 0u) return;

    const uint64_t seq  = ds->gpu_seq_counter;
    const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
    const int self_rank = static_cast<int>(ds->self_rank);
    const uint64_t nb32 = q_elems >> 5;
    const size_t r16_b  = p16l_patch_r16_bytes(static_cast<size_t>(n_u));

    const uint16_t* rx_r16[3];
    const uint16_t* rx_ex_dense[3];
    const uint16_t* tmp_ex[3]{d_extra_tmp0, d_extra_tmp1, d_extra_tmp2};
    uint32_t is_dense[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const uint8_t* pat = ds->rx_buf[sidx][k] + d_scalars[6 + k];
        rx_r16[k]      = reinterpret_cast<const uint16_t*>(pat);
        rx_ex_dense[k] = reinterpret_cast<const uint16_t*>(pat + r16_b);
        is_dense[k]    = d_scalars[3 + k];
    }

    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t u = tid; u < n_u; u += stride) {
        const uint32_t idx = d_uncert_idx[u];
        float vals[4];
        vals[self_rank] = d_local_q_old[idx];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const uint16_t c16 = d_rx_c_stash_old[static_cast<size_t>(k) * q_elems + idx];
            const uint8_t  em8 = d_rx_em_stash_old[static_cast<size_t>(k) * nb32 + (idx >> 5)];
            const uint16_t rv  = __ldcv(rx_r16[k] + u);
            uint16_t ev = 0u;
            if ((rv & 0x8000u) != 0u) {
                ev = (is_dense[k] != 0u) ? __ldcv(rx_ex_dense[k] + u) : tmp_ex[k][u];
            }
            const uint32_t exact_u = ds41::cdfp16::reconstruct_exact_u32_tagged(c16, em8, rv, ev);
            vals[self_rank ^ (k + 1)] = __uint_as_float(exact_u);
        }
        const uint16_t bf = ds41::cdfp16::reduce4_exact_bf16_bits(vals[0], vals[1], vals[2], vals[3]);
        p16l_store_bf16_strided(
            d_out_bf16, d_out_bf16_b, static_cast<size_t>(idx), bf,
            dst_row_stride, band_cols, old_band_col_base, split_ma_sp);
    }
}

static __global__ void p16l_set_hdr_ok_kernel(uint32_t* __restrict__ d_scalars) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        d_scalars[12] = 1u;
    }
}

// ============================================================================
// Host Launch Helpers (100% Async on `comm_stream_`)
// ============================================================================

inline cudaError_t launch_p16l_compact_bmap(
    ds41::comm::GpuRingDevState* d_ds,
    const uint32_t* d_bmap_direct,
    uint32_t expected_rx_band,
    size_t max_slice_bytes,
    size_t q_elems,
    P16lDirectMrWorkspace& ws,
    int block_cap,
    cudaStream_t stream
) {
    const size_t n_words = ds41::cdfp16::bitmap_words(q_elems);
    const int cap = std::max(1, std::min(block_cap > 0 ? block_cap : 8, kP16lScanMaxBlocks));
    const int n_blk = static_cast<int>(std::min<size_t>(
        static_cast<size_t>(cap), std::max<size_t>(1u, (n_words + 255u) / 256u)));
    const unsigned peers = d_bmap_direct ? 1 : kPatchPeers;
    const dim3 grid(n_blk, peers);
    cudaError_t lerr = cudaSuccess;
    p16l_bmap_count_kernel<<<grid, 256, 0, stream>>>(
        d_ds, d_bmap_direct, expected_rx_band,
        static_cast<uint64_t>(max_slice_bytes), static_cast<uint64_t>(n_words),
        ws.d_scan_counts);
    if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
    p16l_scan_counts_and_reset_scalars_kernel<<<dim3(1, peers), kP16lScanMaxBlocks, 0, stream>>>(
        ws.d_scan_counts, n_blk, ws.d_scan_offsets, ws.d_scalars);
    if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
    p16l_bmap_compact_kernel<<<grid, 256, 0, stream>>>(
        d_ds, d_bmap_direct, static_cast<uint64_t>(n_words),
        ws.d_scan_offsets, ws.d_uncert_idx);
    return cudaGetLastError();
}

inline cudaError_t launch_p16l_reserve_tx(
    ds41::comm::GpuDirectRingControl* d_ctrl,
    ds41::comm::GpuRingDevState* d_ds,
    P16lDirectMrWorkspace& ws,
    int band_idx,
    int num_bands,
    size_t q_elems,
    size_t max_slice_bytes,
    size_t r1_codes_bytes,
    size_t pad_zero_start,
    size_t pad_zero_count,
    float* d_local_q_f32,
    cudaStream_t stream
) {
    BandProfile::Timer timer(BandProfile::Reserve, stream);
    const bool is_fp32 = p16l_band_is_fp32(band_idx, num_bands);
    const size_t curr_b = p16l_band_curr_bytes(band_idx, num_bands, q_elems);
    const int p_cur = band_idx % kP16lCyclicPlanes;
    p16l_reserve_tx_slot_kernel<<<1, 32, 0, stream>>>(
        d_ctrl, d_ds,
        static_cast<uint32_t>(band_idx), static_cast<uint32_t>(num_bands),
        static_cast<uint64_t>(q_elems), static_cast<uint64_t>(max_slice_bytes),
        static_cast<uint64_t>(r1_codes_bytes), static_cast<uint64_t>(curr_b),
        is_fp32 ? 1u : 0u,
        static_cast<uint64_t>(pad_zero_start), static_cast<uint64_t>(pad_zero_count),
        d_local_q_f32, ws.d_res16[p_cur]);
    return cudaGetLastError();
}

inline cudaError_t launch_p16l_signal_tx(
    ds41::comm::GpuDirectRingControl* d_ctrl,
    ds41::comm::GpuRingDevState* d_ds,
    size_t max_slice_bytes,
    bool rsbal_enabled,
    cudaStream_t stream,
    uint32_t desc_idx
) {
    const uint32_t flags =
        (rsbal_enabled ? ds41::comm::kRingFlagForceDualRail : ds41::comm::kRingFlagNone) |
        ds41::comm::kRingFlagInlineHint;
    ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
        d_ctrl, ds41::comm::GpuDirectRingOp::ALLTOALL_VAR_BYTES_1HOP,
        static_cast<uint64_t>(max_slice_bytes), 1u, flags, d_ds, static_cast<int>(desc_idx));
    return cudaGetLastError();
}

// Complete RX processing for Band `b` + piggyback preparation for Band `b+1`!
// Must be called AFTER `launch_p16l_reserve_tx(b+1)` (when `b + 1 < num_bands`) so
// `ds->direct_tx_slot[(b+1)%3]` is already populated for zero-stall direct bitmap/patch writes!
inline cudaError_t launch_p16l_wait_process_band(
    ds41::comm::GpuDirectRingControl* d_ctrl,
    ds41::comm::GpuRingDevState* d_ds,
    P16lDirectMrWorkspace& ws,
    int band_idx,
    int num_bands,
    const float* d_local_q_cur,
    const float* d_local_q_old, // Band `b-2` local FP32 quarter (when `b >= 2`, else nullptr)
    uint16_t* d_out_bf16,
    uint16_t* d_out_bf16_b,
    size_t q_elems,
    size_t r1_codes_bytes,
    size_t bmap_bytes,
    size_t max_slice_bytes,
    int dst_row_stride,
    int band_cols,
    int split_ma_sp,
    int block_cap,
    cudaStream_t stream,
    bool skip_ring_wait = false
) {
    const int p_cur = band_idx % kP16lCyclicPlanes;
    const bool is_fp32 = p16l_band_is_fp32(band_idx, num_bands);
    const int red_cap = std::max(1, block_cap > 0 ? block_cap : 4);
    const size_t nb32 = ds41::cdfp16::num_blocks(q_elems);

    cudaError_t lerr = cudaSuccess;
    // 1. Wait for Exchange `b` RX flags from all 3 peers
    if (!skip_ring_wait) {
        BandProfile::Timer wait(band_idx + 1 == num_bands ? BandProfile::Drain : BandProfile::Wait, stream);
        ds41::comm::ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, stream>>>(
            d_ctrl, static_cast<uint64_t>(max_slice_bytes), 40000000u, 0ull, d_ds);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
    }

    // 2. Process current Band `b`: either Certify+Reduce4 (CDFP-16) or Exact FP32 Tail Reduce
    if (!is_fp32) {
        BandProfile::Timer timer(BandProfile::Certify, stream);
        const bool write_nxt_bmap = (band_idx + 1 < num_bands) && p16l_band_carries_bmap(band_idx + 1, num_bands);
        const size_t nxt_bmap_off = write_nxt_bmap
            ? (kP16lHeaderBytes + p16l_band_curr_bytes(band_idx + 1, num_bands, q_elems))
            : 0u;
        const int cert_blk = static_cast<int>(std::min<size_t>(
            static_cast<size_t>(red_cap), std::max<size_t>(1u, (nb32 + 7u) / 8u)));
        p16l_certify_reduce_direct_kernel<<<cert_blk, 256, 0, stream>>>(
            d_ds, d_local_q_cur, d_out_bf16, d_out_bf16_b,
            ws.d_self_bmap[p_cur], ws.d_rx_c_stash[p_cur], ws.d_rx_em_stash[p_cur],
            static_cast<uint32_t>(band_idx), static_cast<uint64_t>(q_elems),
            static_cast<uint64_t>(r1_codes_bytes), static_cast<uint64_t>(max_slice_bytes),
            static_cast<uint64_t>(nxt_bmap_off), static_cast<uint64_t>(bmap_bytes >> 2),
            dst_row_stride, band_cols, band_idx * band_cols, split_ma_sp);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
    } else {
        BandProfile::Timer timer(BandProfile::Tail, stream);
        const int fp32_blk = static_cast<int>(std::min<size_t>(
            static_cast<size_t>(red_cap), std::max<size_t>(1u, ((q_elems >> 2) + 255u) / 256u)));
        p16l_reduce_fp32_tail_direct_kernel<<<fp32_blk, 256, 0, stream>>>(
            d_ds, d_local_q_cur,
            reinterpret_cast<__nv_bfloat16*>(d_out_bf16),
            reinterpret_cast<__nv_bfloat16*>(d_out_bf16_b),
            static_cast<uint64_t>(q_elems),
            dst_row_stride, band_cols, band_idx * band_cols, split_ma_sp);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
    }

    // 3. Apply Band `b-2` exact tagged patches arriving in Exchange `b`
    if (p16l_band_carries_patch(band_idx, num_bands)) {
        BandProfile::Timer timer(BandProfile::Repair, stream);
        const int b_old = band_idx - 2;
        const int p_old = b_old % kP16lCyclicPlanes;
        if ((lerr = launch_p16l_compact_bmap(
                d_ds, ws.d_self_bmap[p_old], static_cast<uint32_t>(band_idx),
                max_slice_bytes, q_elems, ws, red_cap, stream)) != cudaSuccess) return lerr;
        p16l_set_hdr_ok_kernel<<<1, 1, 0, stream>>>(ws.d_scalars);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        p16l_validate_and_scatter_sparse_extra_kernel<<<3, 256, 0, stream>>>(
            d_ds, static_cast<uint32_t>(band_idx), static_cast<uint64_t>(max_slice_bytes),
            ws.d_extra_tmp[0], ws.d_extra_tmp[1], ws.d_extra_tmp[2], ws.d_scalars);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        const int pat_blk = std::max(1, std::min(red_cap, 16));
        p16l_apply_patch_reduce4_direct_kernel<<<pat_blk, 256, 0, stream>>>(
            d_ds, d_local_q_old, ws.d_rx_c_stash[p_old], ws.d_rx_em_stash[p_old],
            ws.d_uncert_idx, ws.d_extra_tmp[0], ws.d_extra_tmp[1], ws.d_extra_tmp[2],
            ws.d_scalars, static_cast<uint64_t>(q_elems),
            d_out_bf16, d_out_bf16_b,
            dst_row_stride, band_cols, b_old * band_cols, split_ma_sp);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
    }

    // 4. Prepare Exchange `b+1` piggyback header & Band `b-1` patches in next reserved TX slot!
    if (band_idx + 1 < num_bands) {
        BandProfile::Timer timer(BandProfile::Pack, stream);
        const int b_nxt = band_idx + 1;
        const bool nxt_fp32  = p16l_band_is_fp32(b_nxt, num_bands);
        const bool nxt_bmap  = p16l_band_carries_bmap(b_nxt, num_bands);
        const bool nxt_patch = p16l_band_carries_patch(b_nxt, num_bands);
        const size_t nxt_curr = p16l_band_curr_bytes(b_nxt, num_bands, q_elems);

        if (!nxt_patch) {
            p16l_write_next_hdr_nopatch_kernel<<<1, 1, 0, stream>>>(
                d_ds, static_cast<uint32_t>(b_nxt), static_cast<uint32_t>(num_bands),
                static_cast<uint64_t>(q_elems), static_cast<uint64_t>(max_slice_bytes),
                static_cast<uint64_t>(nxt_curr), static_cast<uint64_t>(bmap_bytes),
                nxt_fp32 ? 1u : 0u, nxt_bmap ? 1u : 0u);
            if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        } else {
            const int b_prev = band_idx - 1;
            const int p_prev = b_prev % kP16lCyclicPlanes;
            const size_t nxt_bmap_len  = nxt_bmap ? bmap_bytes : 0u;
            const size_t nxt_patch_off = kP16lHeaderBytes + nxt_curr + nxt_bmap_len;
            const int pack_blk = std::max(1, std::min(red_cap, 16));
            // Five launches for all peers. Each grid.y owns separate scratch and TX slice.
            if ((lerr = launch_p16l_compact_bmap(
                    d_ds, nullptr, static_cast<uint32_t>(band_idx),
                    max_slice_bytes, q_elems, ws, red_cap, stream)) != cudaSuccess) return lerr;
            const dim3 grid(pack_blk, kPatchPeers);
            p16l_pack_r16_count_extra_kernel<<<grid, 256, 0, stream>>>(
                d_ds, b_nxt, q_elems, max_slice_bytes, nxt_patch_off,
                ws.d_res16[p_prev], ws.d_uncert_idx, ws.d_scalars);
            if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
            p16l_pack_extra_and_hdr_kernel<<<grid, 256, 0, stream>>>(
                d_ds, b_nxt, num_bands, q_elems, max_slice_bytes, nxt_curr, bmap_bytes,
                nxt_fp32 ? 1u : 0u, nxt_bmap ? 1u : 0u,
                ws.d_res16[p_prev], ws.d_extra16[p_prev], ws.d_uncert_idx, ws.d_scalars);
            if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        }
    }

    return cudaSuccess;
}

inline void preload_p16l_direct_mr_kernels() noexcept {
    cudaFuncAttributes attr{};
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(p16l_reserve_tx_slot_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(p16l_certify_reduce_direct_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(p16l_reduce_fp32_tail_direct_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(p16l_bmap_count_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(p16l_scan_counts_and_reset_scalars_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(p16l_bmap_compact_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(p16l_write_next_hdr_nopatch_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(p16l_pack_r16_count_extra_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(p16l_pack_extra_and_hdr_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(p16l_validate_and_scatter_sparse_extra_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(p16l_apply_patch_reduce4_direct_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(p16l_set_hdr_ok_kernel));
}

} // namespace ds41::prefill_p16l::cuda
