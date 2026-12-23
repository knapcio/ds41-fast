#pragma once
// ============================================================================
// include/ds41_mhc_sharded.cuh - Rank-sharded attention mHC device kernels
// (0-ULP, BINV=1).
//
// Each rank launches 30 CTAs (3 output blocks x 10 contiguous K-splits) reading
// 0.49 MB of raw FP32 hc_attn_fn (4x less than full 120-CTA 1.97 MB). The 10
// splits compress in-kernel via 9 tiny self-resetting group counters into 3
// exact FP32 partial sums per output col (288 B/row/rank, 0% rank skew):
//   - Attention TX (`rt_mhc_shard_split30_dmr_kernel`): runs concurrently with
//     Direct-MR QKV (56 CTAs), writes 288 B/row directly into the Direct-MR TX
//     slot, and shares `wave_sync->qkv_direct_mr_cta_done` (56+30=86 CTAs) so
//     the 86th CTA publishes once with zero pack_tx / signal_kernel launches.
//   - Attention RX (`rt_mhc_shard_dmr_rx_sinkhorn_kernel`): 1 CTA reading all
//     4 ranks' 3 floats directly from the Direct-MR TX/RX slot and running the
//     exact shared Sinkhorn loop (zero intermediate HBM unpack buffer).
//
// Include inside `namespace ds41::runtime { namespace { ... } }` after
// ds41_mhc_sinkhorn.cuh and ds41_mhc_split40.cuh (with ds41_mhc_sharded.hpp
// already included at file scope).
// ============================================================================

#ifndef DS41_MHC_SHARDED_HPP
#error "Include ds41_mhc_sharded.hpp at file scope before ds41_mhc_sharded.cuh"
#endif

__host__ __device__ inline constexpr size_t mhc_shard_payload_byte_off(int rows, int qkv_elems_per_row) {
    return static_cast<size_t>(rows) * static_cast<size_t>(qkv_elems_per_row) * sizeof(uint16_t);
}

// Exact 1-split on-the-fly FP32->3xBF16 MMA computation for M <= 8 (`M_WARPS = 1`).
// Bit-identical to `rt_mhc_project_hilo_tc_split40_kernel<1, true, true>` for
// `(n8_id, sk)` because every address, load, split, MMA, and `d + (dm + dl)`
// reduction matches 1:1.
__device__ __forceinline__ void dev_mhc_split40_single_f32_m8(
    const __nv_bfloat16* __restrict__ h4,       // [M, 4, H]
    const float* __restrict__ hc_fn_f32,        // [24, 4*H]
    int M, int H, int n8_id, int sk,
    uint4 (&smA)[2][16][8],
    uint4 (&smB)[2][3][8][8],
    float& out_s0, float& out_s1
) {
    constexpr int THREADS = 128;
    constexpr int M_TILE  = 16;
    const int tid  = static_cast<int>(threadIdx.x);
    const int mw   = tid >> 5;
    const int lane = tid & 31;
    const int a_row = mw * 16 + (lane & 15);
    const int a_swz = lane & 7;
    const int a_c1  = lane >> 4;
    const int b_row = lane & 7;
    const int b_swz = (n8_id * 8 + b_row) & 7;
    const int b_c3  = (lane >> 3) & 3;

    const int n_blks     = H >> 6;
    const int blk_per_sk = (n_blks + 39) / 40; // 2 for H=5120
    const int db_beg     = sk * blk_per_sk;
    const int db_end     = min(n_blks, db_beg + blk_per_sk);
    const int m_valid    = min(M_TILE, M);
    const uint64_t ef    = dev_evict_first_pol();
    const uint64_t el    = dev_evict_last_pol();

    if (m_valid < M_TILE) {
        const int pad = (M_TILE - m_valid) * 8;
        for (int u = tid; u < pad; u += THREADS) {
            const int mr = m_valid + (u >> 3);
            const int c8 = u & 7;
            smA[0][mr][c8] = make_uint4(0u, 0u, 0u, 0u);
            smA[1][mr][c8] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const int tot_a       = m_valid * 8;
    const int total_steps = (db_end - db_beg) * 4;
    const int H4          = 4 * H;
    const int w_lr        = tid >> 4;
    const int w_idx4      = tid & 15;
    const int w_c8        = w_idx4 >> 1;
    const int w_half      = w_idx4 & 1;
    const int w_swz       = w_c8 ^ w_lr;
    const size_t w_row_base =
        static_cast<size_t>(n8_id * 8 + w_lr) * static_cast<size_t>(H4) + static_cast<size_t>(w_idx4 << 2);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float dm0 = 0.0f, dm1 = 0.0f, dm2 = 0.0f, dm3 = 0.0f;
    float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f;

    auto issue_step_a = [&](int step, int buf) {
        const int d_blk = db_beg + (step >> 2);
        const int r     = step & 3;
        const int col   = d_blk << 6;
        for (int u = tid; u < tot_a; u += THREADS) {
            const int mr = u >> 3;
            const int c8 = u & 7;
            dev_cp_async_16b_pol(
                &smA[buf][mr][c8 ^ (mr & 7)],
                reinterpret_cast<const uint4*>(h4 + (static_cast<size_t>(mr) * 4 + r) * H + col) + c8, el);
        }
        dev_cp_async_commit();
    };

    auto load_w_step = [&](int step) -> float4 {
        const int d_blk = db_beg + (step >> 2);
        const int r     = step & 3;
        const int col   = d_blk << 6;
        const float* src = hc_fn_f32 + w_row_base + static_cast<size_t>(r) * H + col;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        float4 v;
        asm("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
            : "l"(src), "l"(ef));
        return v;
#else
        return *reinterpret_cast<const float4*>(src);
#endif
    };

    auto split_store_w = [&](const float4& f, int buf) {
        uint32_t hi0, mid0, lo0, hi1, mid1, lo1;
        dev_mhc_split_pair3_f32(f.x, f.y, hi0, mid0, lo0);
        dev_mhc_split_pair3_f32(f.z, f.w, hi1, mid1, lo1);
        reinterpret_cast<uint2*>(&smB[buf][0][w_lr][w_swz])[w_half] = make_uint2(hi0, hi1);
        reinterpret_cast<uint2*>(&smB[buf][1][w_lr][w_swz])[w_half] = make_uint2(mid0, mid1);
        reinterpret_cast<uint2*>(&smB[buf][2][w_lr][w_swz])[w_half] = make_uint2(lo0, lo1);
    };

    auto run_mma_cur = [&](int cur) {
        if (mw == 0) {
            #pragma unroll
            for (int ks2 = 0; ks2 < 2; ++ks2) {
                const int c4 = ks2 * 4;
                uint32_t a0, a1, a2, a3, na0, na1, na2, na3;
                uint32_t b0, b1, b2, b3;
                dev_ldmatrix_x4(a0, a1, a2, a3, &smA[cur][a_row][(c4 + a_c1) ^ a_swz]);
                dev_ldmatrix_x4(na0, na1, na2, na3, &smA[cur][a_row][(c4 + 2 + a_c1) ^ a_swz]);
                dev_ldmatrix_x4(b0, b1, b2, b3, &smB[cur][0][b_row][(c4 + b_c3) ^ b_swz]);
                dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                dev_mma_m16n8k16_bf16(d0, d1, d2, d3, na0, na1, na2, na3, b2, b3);
                dev_ldmatrix_x4(b0, b1, b2, b3, &smB[cur][1][b_row][(c4 + b_c3) ^ b_swz]);
                dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, a0, a1, a2, a3, b0, b1);
                dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, na0, na1, na2, na3, b2, b3);
                dev_ldmatrix_x4(b0, b1, b2, b3, &smB[cur][2][b_row][(c4 + b_c3) ^ b_swz]);
                dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, b0, b1);
                dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, na0, na1, na2, na3, b2, b3);
            }
        }
    };

    float4 w0{}, w1{}, w2{}, w3{};
    if (total_steps > 0) {
        issue_step_a(0, 0);
        w0 = load_w_step(0);
        if (1 < total_steps) w1 = load_w_step(1);
        if (2 < total_steps) w2 = load_w_step(2);
        if (3 < total_steps) w3 = load_w_step(3);
        split_store_w(w0, 0);
        dev_cp_async_wait0();
        __syncthreads();
    }

    auto run_step4 = [&](int step, const float4& w_nxt, float4& w_refill) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < total_steps) {
            issue_step_a(step + 1, nxt);
            if (step + 4 < total_steps) {
                w_refill = load_w_step(step + 4);
            }
        }
        run_mma_cur(cur);
        if (step + 1 < total_steps) {
            split_store_w(w_nxt, nxt);
            dev_cp_async_wait0();
            __syncthreads();
        }
    };

    for (int base = 0; base < total_steps; base += 4) {
        run_step4(base + 0, w1, w0);
        if (base + 1 < total_steps) run_step4(base + 1, w2, w1);
        if (base + 2 < total_steps) run_step4(base + 2, w3, w2);
        if (base + 3 < total_steps) run_step4(base + 3, w0, w3);
    }

    out_s0 = d0 + (dm0 + dl0);
    out_s1 = d1 + (dm1 + dl1);
}

// Acq-rel group arrival counter helper (self-resetting).
__device__ __forceinline__ bool dev_mhc_group_last_arrival(uint32_t* ctr, uint32_t expected) {
    uint32_t prev = 0u;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(ctr) : "memory");
    if (prev + 1u != expected) return false;
    *ctr = 0u;
    return true;
}

// Reduce a rank's 2-split or 4-split group from L2-cached `stage_splits` and
// write `M x 8` floats to the Direct-MR TX slot via `__stcg`.
template <class Shape>
__device__ __forceinline__ void dev_mhc_reduce_and_store_group_warp0(
    const float* __restrict__ stage_splits,
    float* __restrict__ dst_payload,
    int M, int n8_id, int grp, int local_beg, int grp_cnt, int lane
) {
    namespace sh = ds41::mhc_sharded;
    const int row = lane >> 2;
    const int c0  = n8_id * 8 + (lane & 3) * 2;
    if (row >= M) return;
    auto reduce_col = [&](int col) -> float {
        const float* p = stage_splits + sh::local_stage_index<Shape::kSplitsLocal>(row, col, local_beg);
        const float s0 = __ldcg(p + 0);
        const float s1 = __ldcg(p + 1);
        const float lo = __fadd_rn(s0, s1);
        if (grp_cnt == 2) return lo;
        const float s2 = __ldcg(p + 2);
        const float s3 = __ldcg(p + 3);
        const float hi = __fadd_rn(s2, s3);
        return __fadd_rn(lo, hi);
    };
    const float v0 = reduce_col(c0 + 0);
    const float v1 = reduce_col(c0 + 1);
    float* out = dst_payload + sh::payload_index<Shape::kGroups>(row, grp, c0);
    __stcg(out + 0, v0);
    __stcg(out + 1, v1);
}

// ============================================================================
// Attention Sender: 30 CTAs (`dim3(3, 1, 10)`) running on `s_mhc_` alongside
// Direct-MR QKV (56 CTAs on `stream_`). Writes 288 B/row directly into the
// Direct-MR TX slot and shares `wave_sync->qkv_direct_mr_cta_done` (86 CTAs
// total) so whichever CTA finishes 86th signals the ring once.
// ============================================================================
__global__ __launch_bounds__(128, 4) void rt_mhc_shard_split30_dmr_kernel(
    const __nv_bfloat16* __restrict__ h4,
    const float* __restrict__ hc_fn_f32,
    float* __restrict__ stage_splits,       // [M, 24, 10] in d_mhc_split_scratch_
    uint32_t* __restrict__ grp_ctr,         // [9] self-resetting
    int M, int H, int rank,
    ds41::comm::GpuDirectRingControl* __restrict__ dmr_ctrl,
    ds41::comm::GpuRingDevState* __restrict__ dmr_ds,
    ds41::wormhole::WormholeSharedWaveSync* __restrict__ wave_sync,
    size_t byte_off,
    uint32_t total_wave_ctas,               // qkv_ctas (56) + 30 = 86
    uint64_t total_elems_u16,               // M * (448 + 144)
    uint32_t ring_flags,
    uint64_t* __restrict__ seq_out
) {
    using Shape = ds41::mhc_sharded::FourRankShape;
#include "ds41_mhc_shard_tx_body.cuh"
}

// Three ranks: `dim3(3, 1, 4 * SUMS)`, 36 CTAs on ranks 0 and 1, 48 on rank 2. Everything else is as above.
template <int SUMS>
__global__ __launch_bounds__(128, 4) void rt_mhc_shard3_tx_dmr_kernel(
    const __nv_bfloat16* __restrict__ h4,
    const float* __restrict__ hc_fn_f32,
    float* __restrict__ stage_splits,       // [M, 24, 4 * SUMS] in d_mhc_split_scratch_
    uint32_t* __restrict__ grp_ctr,         // [3 * SUMS] self-resetting
    int M, int H, int rank,
    ds41::comm::GpuDirectRingControl* __restrict__ dmr_ctrl,
    ds41::comm::GpuRingDevState* __restrict__ dmr_ds,
    ds41::wormhole::WormholeSharedWaveSync* __restrict__ wave_sync,
    size_t byte_off,
    uint32_t total_wave_ctas,               // QKV CTAs + 12 * SUMS
    uint64_t total_elems_u16,               // M * kTp3SlotU16PerRow
    uint32_t ring_flags,
    uint64_t* __restrict__ seq_out
) {
    using Shape = ds41::mhc_sharded::WholeSumShape<SUMS>;
#include "ds41_mhc_shard_tx_body.cuh"
}

// ============================================================================
// Attention Receiver: 1 CTA (`<<<1, 128>>>`, 2 rows per warp, 16 lanes per row)
// reading all 4 ranks' 3-float group partials directly from Direct-MR TX/RX
// slots and running the shared Sinkhorn loop.
// ============================================================================
__global__ __launch_bounds__(128) void rt_mhc_shard_dmr_rx_sinkhorn_kernel(
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    const uint64_t* __restrict__ seq_in,
    size_t byte_off,
    int rows,
    const float* __restrict__ rsqrt_vals,
    const void* __restrict__ hc_scale, uint32_t scale_dtype,
    const void* __restrict__ hc_base,  uint32_t base_dtype,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb
) {
    if (ds->fault_cached != 0u) return;
    namespace sh = ds41::mhc_sharded;
    const uint64_t seq  = *seq_in;
    const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
    const int self      = static_cast<int>(ds->self_rank);
    const float* rp[4];
    #pragma unroll
    for (int rk = 0; rk < 4; ++rk) {
        const uint8_t* src = (rk == self)
            ? ds->tx_buf[sidx]
            : ds->rx_buf[sidx][ds41::comm::ring_peer_index(self, rk)];
        rp[rk] = reinterpret_cast<const float*>(src + byte_off);
    }

    constexpr int kLoadWarps = 4, kRowsPerWarp = 2;
    const int tid = static_cast<int>(threadIdx.x);
    const int mw = tid >> 5, lane = tid & 31;
    const int first = mw * kRowsPerWarp + (lane >> 4);
    for (int m = first; m < rows; m += kRowsPerWarp * kLoadWarps) {
        auto load_mx = [&](int col) -> float {
            float r[4][3];
            #pragma unroll
            for (int rk = 0; rk < 4; ++rk) {
                const float* base = rp[rk];
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    r[rk][g] = __ldcg(base + sh::payload_index(m, g, col));
                }
            }
            return sh::reduce_rank_groups_to_f32(r[0], r[1], r[2], r[3]);
        };
        dev_mhc_sinkhorn_from_loader<true>(
            m, lane & 15, load_mx, rsqrt_vals,
            hc_scale, scale_dtype, hc_base, base_dtype,
            out_pre, out_post, out_comb);
    }
}

// Three ranks: 3 + 3 + 4 sums, each behind the QKV columns of its sender.
__global__ __launch_bounds__(128) void rt_mhc_shard3_dmr_rx_sinkhorn_kernel(
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    const uint64_t* __restrict__ seq_in,
    int rows,
    const float* __restrict__ rsqrt_vals,
    const void* __restrict__ hc_scale, uint32_t scale_dtype,
    const void* __restrict__ hc_base,  uint32_t base_dtype,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb
) {
    if (ds->fault_cached != 0u) return;
    namespace sh = ds41::mhc_sharded;
    const uint32_t sidx = ds41::comm::ring_slot_index(*seq_in, ds->initial_seq);
    const int self      = static_cast<int>(ds->self_rank);
    const float* rp[3];
    #pragma unroll
    for (int rk = 0; rk < 3; ++rk) {
        const uint8_t* src = (rk == self) ? ds->tx_buf[sidx]
                                          : ds->rx_buf[sidx][ds41::tp::peer_index(self, rk, 3)];
        rp[rk] = reinterpret_cast<const float*>(src + sh::tp3_payload_byte_off(rk, rows));
    }
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
    for (int m = (tid >> 5) * 2 + (lane >> 4); m < rows; m += 8) { // 4 warps x 2 rows, as above
        auto load_mx = [&](int col) -> float {
            float r0[3], r1[3], r2[4];
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                r0[g] = __ldcg(rp[0] + sh::payload_index<3>(m, g, col));
                r1[g] = __ldcg(rp[1] + sh::payload_index<3>(m, g, col));
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) r2[g] = __ldcg(rp[2] + sh::payload_index<4>(m, g, col));
            return sh::reduce_three_ranks_to_f32(r0, r1, r2);
        };
        dev_mhc_sinkhorn_from_loader<true>(
            m, lane & 15, load_mx, rsqrt_vals,
            hc_scale, scale_dtype, hc_base, base_dtype,
            out_pre, out_post, out_comb);
    }
}

// Two ranks: 5 + 5 whole sums of 4 behind each rank's 896 QKV columns (0-ULP bit-identical to unsharded split40).
__global__ __launch_bounds__(128) void rt_mhc_shard2_dmr_rx_sinkhorn_kernel(
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    const uint64_t* __restrict__ seq_in,
    int rows,
    const float* __restrict__ rsqrt_vals,
    const void* __restrict__ hc_scale, uint32_t scale_dtype,
    const void* __restrict__ hc_base,  uint32_t base_dtype,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb
) {
    if (ds->fault_cached != 0u) return;
    namespace sh = ds41::mhc_sharded;
    const uint32_t sidx = ds41::comm::ring_slot_index(*seq_in, ds->initial_seq);
    const int self      = static_cast<int>(ds->self_rank);
    const size_t boff   = sh::tp2_payload_byte_off(rows);
    const float* rp[2];
    #pragma unroll
    for (int rk = 0; rk < 2; ++rk) {
        const uint8_t* src = (rk == self) ? ds->tx_buf[sidx] : ds->rx_buf[sidx][0];
        rp[rk] = reinterpret_cast<const float*>(src + boff);
    }
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
    for (int m = (tid >> 5) * 2 + (lane >> 4); m < rows; m += 8) {
        auto load_mx = [&](int col) -> float {
            float r0[5], r1[5];
            #pragma unroll
            for (int g = 0; g < 5; ++g) {
                r0[g] = __ldcg(rp[0] + sh::payload_index<5>(m, g, col));
                r1[g] = __ldcg(rp[1] + sh::payload_index<5>(m, g, col));
            }
            return sh::reduce_two_ranks_to_f32(r0, r1);
        };
        dev_mhc_sinkhorn_from_loader<true>(
            m, lane & 15, load_mx, rsqrt_vals,
            hc_scale, scale_dtype, hc_base, base_dtype,
            out_pre, out_post, out_comb);
    }
}

// ============================================================================
// Launchers for either world size.
// ============================================================================
inline void launch_mhc_shard_tx(
    int world, int rank, const __nv_bfloat16* h4, const float* hc_fn_f32, float* stage_splits, uint32_t* grp_ctr,
    int M, int H, ds41::comm::GpuDirectRingControl* ctrl, ds41::comm::GpuRingDevState* ds,
    ds41::wormhole::WormholeSharedWaveSync* wave_sync, size_t byte_off, uint32_t total_wave_ctas,
    uint64_t total_elems_u16, uint32_t ring_flags, uint64_t* seq_out, cudaStream_t stream
) {
    namespace sh = ds41::mhc_sharded;
    if (world == 2) {
        rt_mhc_shard3_tx_dmr_kernel<sh::kTp2Sums><<<dim3(sh::kShardGridX, 1, 4 * sh::kTp2Sums), 128, 0, stream>>>(
            h4, hc_fn_f32, stage_splits, grp_ctr, M, H, rank, ctrl, ds, wave_sync, byte_off,
            total_wave_ctas, total_elems_u16, ring_flags, seq_out);
    } else if (world == 3 && sh::tp3_sums(rank) == 4) {
        rt_mhc_shard3_tx_dmr_kernel<4><<<dim3(sh::kShardGridX, 1, 16), 128, 0, stream>>>(
            h4, hc_fn_f32, stage_splits, grp_ctr, M, H, rank, ctrl, ds, wave_sync, byte_off,
            total_wave_ctas, total_elems_u16, ring_flags, seq_out);
    } else if (world == 3) {
        rt_mhc_shard3_tx_dmr_kernel<3><<<dim3(sh::kShardGridX, 1, 12), 128, 0, stream>>>(
            h4, hc_fn_f32, stage_splits, grp_ctr, M, H, rank, ctrl, ds, wave_sync, byte_off,
            total_wave_ctas, total_elems_u16, ring_flags, seq_out);
    } else {
        rt_mhc_shard_split30_dmr_kernel<<<dim3(sh::kShardGridX, 1, sh::kShardGridZ), 128, 0, stream>>>(
            h4, hc_fn_f32, stage_splits, grp_ctr, M, H, rank, ctrl, ds, wave_sync, byte_off,
            total_wave_ctas, total_elems_u16, ring_flags, seq_out);
    }
}

inline void launch_mhc_shard_rx(
    int world, const ds41::comm::GpuRingDevState* ds, const uint64_t* seq_in, int rows, const float* rsqrt_vals,
    const void* hc_scale, uint32_t scale_dtype, const void* hc_base, uint32_t base_dtype,
    float* out_pre, float* out_post, float* out_comb, cudaStream_t stream
) {
    if (world == 2) {
        rt_mhc_shard2_dmr_rx_sinkhorn_kernel<<<1, 128, 0, stream>>>(
            ds, seq_in, rows, rsqrt_vals, hc_scale, scale_dtype, hc_base, base_dtype, out_pre, out_post, out_comb);
    } else if (world == 3) {
        rt_mhc_shard3_dmr_rx_sinkhorn_kernel<<<1, 128, 0, stream>>>(
            ds, seq_in, rows, rsqrt_vals, hc_scale, scale_dtype, hc_base, base_dtype, out_pre, out_post, out_comb);
    } else {
        rt_mhc_shard_dmr_rx_sinkhorn_kernel<<<1, 128, 0, stream>>>(
            ds, seq_in, mhc_shard_payload_byte_off(rows, ds41::kQLoraRank / 4 + ds41::kHeadDim / 4), rows, rsqrt_vals,
            hc_scale, scale_dtype, hc_base, base_dtype, out_pre, out_post, out_comb);
    }
}
