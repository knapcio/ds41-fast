#pragma once
// The kernels of one prefill wave of one or two nodes, shared by the runtime and tests/test_tp2_prefill_waves_gpu.cu.
// Tables, exactness and the switch: ds41_tp2_prefill_tma.hpp.
// Like the P24A header it opens no namespace: include it inside ds41::runtime, behind ds41_prefill_w2_l2reuse.cuh.
// ds41_prefill_w1w3_pipe.cuh and ds41_tp2_prefill_tma.hpp must already be included at global scope.

// JoinedRows for P24A.
struct P24aJoinedRows : P24aJoinedTag, ds41::tp2_prefill_tma::JoinedRows {
    template <class T>
    __device__ __forceinline__ T* row(T* const (&base)[ds41::tp2_prefill_tma::kJoinMaxChunks], int tok, int stride) const {
        namespace tma = ds41::tp2_prefill_tma;
        return base[tok >> tma::kJoinShift] + static_cast<size_t>(tok & (tma::kJoinRows - 1)) * stride;
    }
};

struct Tp2WaveLaunch {
    // The chunk. `shared` is the output of the shared expert and may alias `out`.
    const uint8_t* act_fp8;
    const uint8_t* act_scale;
    const float*   shared;
    float*         out;
    int            M;
    int            inter = ds41::tp2_prefill_tma::kInter; // expert columns: 1,152 (W=2) or 2,304 (W=1)
    // CSR of the experts in this wave. The offsets count from the first pair of the chunk.
    const int32_t* expert_rows;
    const float*   pair_rw;
    const uint8_t* pair_slot;
    const int32_t* expert_offs;
    const int32_t* active_exp;
    const int32_t* num_active;
    int            experts;
    int            pairs;
    bool           only; // no other wave of this chunk exists
    bool           pipe = false; // W1/W3 in the pipelined kernel, whose maps `table` holds
    const ds41::tp2_prefill_tma::WaveTable* table;
    // Tiles of 128 rows for W2.
    const int32_t* tile_ei;
    const int32_t* tile_moff;
    const int32_t* num_tiles;
    // Scratch.
    void*     work_items;
    int32_t*  num_work;
    int       work_cap;
    uint8_t*  inter_fp8;
    uint8_t*  inter_scale;
    float*    band;
    uint32_t* ticket; // [M, kW2Bands], zero before the first wave and after the last
    uint32_t* w2_ctr; // zero
    int       sm_count;
    bool      one_fence; // DS41_W2_ONE_FENCE
    // Not null: the CSR joins the rows of several chunks. Then act_fp8, act_scale, out and ticket are not read, shared
    // only as a flag, and M is no more than an estimate of the rows.
    const ds41::tp2_prefill_tma::JoinedRows* joined = nullptr;
};

template <bool FRESH, bool DISCARD, bool ONE_FENCE, int I>
void launch_tp2_wave_w2(const Tp2WaveLaunch& w, float* acc, int group, cudaStream_t stream) {
    namespace tma = ds41::tp2_prefill_tma;
    rt_prefill_moe_w2_p24a_kernel<DISCARD, false, false, false, P24aRawTx, FRESH, ONE_FENCE, false, I>
        <<<w.sm_count, 512, 65536, stream>>>(
            w.inter_fp8, w.inter_scale, w.expert_rows, w.pair_slot, w.expert_offs, w.active_exp,
            w.tile_ei, w.tile_moff, w.num_tiles, w.table->w2, w.table->s2, nullptr,
            w.shared, acc, w.ticket, w.out, w.w2_ctr, ds41::kHiddenSize, 0, tma::kW2Bands, ds41::kHiddenSize, 0, false, group,
            nullptr, 0u, /*q_rows=*/w.M, 0, 0, 0, nullptr, 0, /*m_est_override=*/w.M);
}

template <bool ONE_FENCE, int I>
void launch_tp2_wave_w2_joined(const Tp2WaveLaunch& w, cudaStream_t stream) {
    namespace tma = ds41::tp2_prefill_tma;
    const P24aJoinedRows rows{{}, *w.joined};
    rt_prefill_moe_w2_p24a_kernel<false, false, false, false, P24aJoinedRows, true, ONE_FENCE, false, I>
        <<<w.sm_count, 512, 65536, stream>>>(
            w.inter_fp8, w.inter_scale, w.expert_rows, w.pair_slot, w.expert_offs, w.active_exp,
            w.tile_ei, w.tile_moff, w.num_tiles, w.table->w2, w.table->s2, nullptr,
            w.shared, nullptr, nullptr, nullptr, w.w2_ctr, ds41::kHiddenSize, 0, tma::kW2Bands, ds41::kHiddenSize, 0, false,
            tma::kW2Bands, nullptr, 0u, /*q_rows=*/w.M, 0, 0, 0, nullptr, 0, /*m_est_override=*/w.M, -1, 0, nullptr, nullptr,
            nullptr, nullptr, 0, size_t{0}, false, rows);
}

// Calls fn(std::integral_constant<int, width>) with the width of the wave kernels.
template <class Fn>
auto with_tp2_wave_width(int inter, Fn&& fn) {
    namespace tma = ds41::tp2_prefill_tma;
    return inter == tma::kInterTp1 ? fn(std::integral_constant<int, tma::kInterTp1>{})
                                   : fn(std::integral_constant<int, tma::kInter>{});
}

// Shared memory of the W2 kernels below. Once at startup.
inline cudaError_t init_tp2_wave_w2(int inter) {
    return with_tp2_wave_width(inter, [](auto w) {
        constexpr int I = decltype(w)::value;
        const auto set = [](auto kernel) {
            return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        };
        for (const cudaError_t e : {set(rt_prefill_moe_w2_p24a_kernel<false, false, false, false, P24aRawTx, true, false, false, I>),
                                    set(rt_prefill_moe_w2_p24a_kernel<true, false, false, false, P24aRawTx, false, false, false, I>),
                                    set(rt_prefill_moe_w2_p24a_kernel<false, false, false, false, P24aRawTx, true, true, false, I>),
                                    set(rt_prefill_moe_w2_p24a_kernel<true, false, false, false, P24aRawTx, false, true, false, I>)}) {
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    });
}

// DS41_TP2_PREFILL_W2_HINTS exists for the one form of the single W2 pass that the runtime uses by default: two nodes,
// the shared expert in the bands, one fence. Any other form runs without hints.
template <bool DISCARD, bool FUSED, bool FRESH, int I>
inline constexpr bool tp2_w2_hints_v = DISCARD && FUSED && !FRESH && I == ds41::tp2_prefill_tma::kInter;
inline cudaError_t init_tp2_w2_hints() {
    return cudaFuncSetAttribute(
        rt_prefill_moe_w2_p24a_kernel<true, true, false, false, P24aRawTx, false, true, false, ds41::tp2_prefill_tma::kInter, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
}

// The same for W1/W3 and W2 of a joined launch.
inline cudaError_t init_tp2_join_kernels(int inter) {
    const cudaError_t err = ds41::prefill_w1w3_p24d::init_prefill_w1w3_joined_kernel_attributes();
    if (err != cudaSuccess) return err;
    return with_tp2_wave_width(inter, [](auto w) {
        constexpr int I = decltype(w)::value;
        const auto set = [](auto kernel) {
            return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        };
        const cudaError_t e = set(rt_prefill_moe_w2_p24a_kernel<false, false, false, false, P24aJoinedRows, true, false, false, I>);
        return e != cudaSuccess ? e : set(rt_prefill_moe_w2_p24a_kernel<false, false, false, false, P24aJoinedRows, true, true, false, I>);
    });
}

// Adds one chunk to the joined CSR of a sweep. The rows of its active expert i go to first[i] and behind.
__global__ void rt_tp2_join_csr_kernel(
    const int32_t* __restrict__ offs, const int32_t* __restrict__ rows, const float* __restrict__ rw,
    const uint8_t* __restrict__ slot, int n_act, int pairs, int chunk, const int32_t* __restrict__ first,
    int32_t* __restrict__ to_rows, float* __restrict__ to_rw, uint8_t* __restrict__ to_slot) {
    const int step = static_cast<int>(gridDim.x * blockDim.x);
    int e = 0; // the pairs of a thread ascend
    for (int p = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); p < pairs; p += step) {
        int lo = e, hi = n_act; // offs[lo] <= p < offs[hi]
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (__ldg(offs + mid) <= p) lo = mid;
            else hi = mid;
        }
        e = lo;
        const int to = __ldg(first + e) + (p - __ldg(offs + e));
        to_rows[to] = (chunk << ds41::tp2_prefill_tma::kJoinShift) | __ldg(rows + p);
        to_rw[to]   = __ldg(rw + p);
        to_slot[to] = __ldg(slot + p);
    }
}

// The first half of a wave. It reads neither `shared`, `out` and `band` nor the tiles and the tickets.
inline cudaError_t launch_tp2_wave_w1w3(const Tp2WaveLaunch& w, cudaStream_t stream) {
    namespace p24d = ds41::prefill_w1w3_p24d;
    const int blocks = ds41::tp2_prefill_tma::w1w3_blocks(w.pairs, w.experts, w.inter);
    if (w.pipe && w.joined) return cudaErrorInvalidValue; // the pipelined kernel cannot read joined rows, and `table` holds its maps
    if (w.pipe) {
        with_tp2_wave_width(w.inter, [&](auto width) {
            p24d::rt_p24d_build_work_96_kernel<decltype(width)::value><<<1, ds41::kNumRoutedExperts, 0, stream>>>(
                w.expert_offs, w.num_active, p24d::compute_n_tiles_192(w.inter), blocks, false,
                static_cast<p24d::P24dWorkItem*>(w.work_items), w.num_work, false, -1, nullptr, nullptr, nullptr, 1, true);
        });
        const ds41::paired_32k::AgSplit4 rows{{w.act_fp8, w.act_fp8, w.act_fp8, w.act_fp8}, {w.M, w.M, w.M}, ds41::kHiddenSize};
        return p24d::launch_prefill_moe_w1w3_pipe(
            rows, w.expert_rows, w.pair_rw, w.expert_offs, w.active_exp, w.work_items, w.num_work, w.work_cap, nullptr, nullptr,
            w.table->s1, nullptr, w.table->s3, nullptr, w.table->w1, w.table->w3, w.inter_fp8, w.inter_scale, w.inter,
            w.sm_count, stream, w.act_scale);
    }
    const uint8_t no_stack[128]{};
    p24d::launch_prefill_moe_w1w3_p24d(
        w.act_fp8, w.act_scale, w.expert_rows, w.pair_rw, w.expert_offs, w.active_exp, w.num_active,
        w.work_items, w.num_work, w.work_cap, w.M,
        w.table->w1, w.table->s1, nullptr, w.table->w3, w.table->s3, nullptr, no_stack, no_stack, false,
        w.inter_fp8, w.inter_scale, ds41::kHiddenSize, w.inter, stream, nullptr, 0, 0, -2, false, false, -1, false, true, blocks,
        w.joined);
    return cudaGetLastError();
}

// W1/W3, then W2 into the output.
inline cudaError_t launch_tp2_prefill_wave_tma(const Tp2WaveLaunch& w, cudaStream_t stream) {
    namespace tma = ds41::tp2_prefill_tma;
    const cudaError_t err = launch_tp2_wave_w1w3(w, stream);
    if (err != cudaSuccess) return err;
    return with_tp2_wave_width(w.inter, [&](auto width) {
        constexpr int I = decltype(width)::value;
        const auto w2 = [&](auto one_fence) {
            constexpr bool kOne = decltype(one_fence)::value;
            if (w.joined) {
                launch_tp2_wave_w2_joined<kOne, I>(w, stream);
            } else if (w.only) {
                // Every slot of a row is here: accumulate a few bands at a time in the L2-resident band buffer.
                launch_tp2_wave_w2<false, true, kOne, I>(w, w.band, ds41::prefill_p16b::w2_accumulator_tiles(w.M), stream);
            } else {
                launch_tp2_wave_w2<true, false, kOne, I>(w, w.out, tma::kW2Bands, stream);
            }
        };
        if (w.one_fence) w2(std::true_type{}); else w2(std::false_type{});
        return cudaGetLastError();
    });
}

// DS41_TP2_PREFILL_ONE_W2: copies of the W2 half of cold experts, so that their slots are free before W2 runs.
struct Tp2W2Copies {
    static constexpr int kMax = 64;
    const uint8_t* src[kMax];
    uint8_t*       dst[kMax];
    int            n;
    size_t         bytes; // of each, a multiple of 16
};
static __global__ void rt_tp2_copy_w2_kernel(Tp2W2Copies c) {
    const size_t at = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x, end = c.bytes / sizeof(uint4);
    for (int i = 0; i < c.n; ++i) {
        const uint4* const src = reinterpret_cast<const uint4*>(c.src[i]);
        uint4* const       dst = reinterpret_cast<uint4*>(c.dst[i]);
        for (size_t u = at; u < end; u += step) dst[u] = src[u];
    }
}
inline cudaError_t launch_tp2_copy_w2(const Tp2W2Copies& c, int sm_count, cudaStream_t stream) {
    if (c.n <= 0) return cudaSuccess;
    if (c.n > Tp2W2Copies::kMax || (c.bytes % sizeof(uint4)) != 0u) return cudaErrorInvalidValue;
    rt_tp2_copy_w2_kernel<<<2 * sm_count, 256, 0, stream>>>(c);
    return cudaGetLastError();
}

// Some columns of a band as slot 5 of P24A stores them for two ranks, from an output that is complete already: the rows of
// this rank to `own`, those of the other one into the reserved send buffer.
struct Tp2RowsToBand {
    const float* rows; // M x H
    int          M, col0, cols, col_in_band, band_cols, q_rows;
    const ds41::comm::GpuRingDevState* ring;
    uint32_t     desc_idx;
    float*       own;
};
static __global__ void rt_tp2_rows_to_band_kernel(Tp2RowsToBand b) {
    const ds41::comm::GpuRingDirectTxSlot& tx = b.ring->direct_tx_slot[b.desc_idx % ds41::comm::kGpuDirectRingSlots];
    float* const tx_base = tx.ok ? tx.tx_base : nullptr; // without one the signal behind the band reports the fault
    const size_t q_elems = static_cast<size_t>(b.q_rows) * static_cast<size_t>(b.band_cols);
    const uint64_t ef = dev_evict_first_pol();
    for (int r = static_cast<int>(blockIdx.x); r < b.M; r += static_cast<int>(gridDim.x)) {
        const auto to = ds41::prefill_p16b::w2_direct_mr_map_token_for<2>(
            r, static_cast<int>(tx.self_rank), b.q_rows, b.band_cols, b.col_in_band, 0, 0, 0, -1);
        if (to.peer_k >= 0 && !tx_base) continue;
        const float4* const src = reinterpret_cast<const float4*>(b.rows + static_cast<size_t>(r) * kHiddenSize + b.col0);
        float4* const dst = reinterpret_cast<float4*>(
            (to.peer_k < 0 ? b.own : tx_base + static_cast<size_t>(to.peer_k) * q_elems) + to.elem_off);
        for (int c = static_cast<int>(threadIdx.x); c < b.cols / 4; c += static_cast<int>(blockDim.x)) {
            dev_st_f4_cg_pol(dst + c, src[c], ef);
        }
    }
}
inline cudaError_t launch_tp2_rows_to_band(const Tp2RowsToBand& b, int sm_count, cudaStream_t stream) {
    if (!b.rows || !b.ring || !b.own || b.M <= 0 || b.cols <= 0 || (b.cols | b.col0 | b.col_in_band) % 4 != 0) return cudaErrorInvalidValue;
    rt_tp2_rows_to_band_kernel<<<4 * sm_count, 256, 0, stream>>>(b);
    return cudaGetLastError();
}
