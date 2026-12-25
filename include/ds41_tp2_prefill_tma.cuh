#pragma once
// The kernels of one prefill wave of one or two nodes, shared by the runtime and tests/test_tp2_prefill_waves_gpu.cu.
// Tables, exactness and the switch: ds41_tp2_prefill_tma.hpp.
// Like the P24A header it opens no namespace: include it inside ds41::runtime, behind ds41_prefill_w2_l2reuse.cuh.
// ds41_prefill_w1w3_tiled.cuh and ds41_tp2_prefill_tma.hpp must already be included at global scope.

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
};

template <bool FRESH, bool DISCARD, int I>
void launch_tp2_wave_w2(const Tp2WaveLaunch& w, float* acc, int group, cudaStream_t stream) {
    namespace tma = ds41::tp2_prefill_tma;
    rt_prefill_moe_w2_p24a_kernel<DISCARD, false, false, false, P24aRawTx, FRESH, false, false, I>
        <<<w.sm_count, 512, 65536, stream>>>(
            w.inter_fp8, w.inter_scale, w.expert_rows, w.pair_slot, w.expert_offs, w.active_exp,
            w.tile_ei, w.tile_moff, w.num_tiles, w.table->w2, w.table->s2, nullptr,
            w.shared, acc, w.ticket, w.out, w.w2_ctr, ds41::kHiddenSize, 0, tma::kW2Bands, ds41::kHiddenSize, 0, false, group,
            nullptr, 0u, /*q_rows=*/w.M, 0, 0, 0, nullptr, 0, /*m_est_override=*/w.M);
}

// Calls fn(std::integral_constant<int, width>) with the width of the wave kernels.
template <class Fn>
auto with_tp2_wave_width(int inter, Fn&& fn) {
    namespace tma = ds41::tp2_prefill_tma;
    return inter == tma::kInterTp1 ? fn(std::integral_constant<int, tma::kInterTp1>{})
                                   : fn(std::integral_constant<int, tma::kInter>{});
}

// Shared memory of the two W2 kernels below. Once at startup.
inline cudaError_t init_tp2_wave_w2(int inter) {
    return with_tp2_wave_width(inter, [](auto w) {
        constexpr int I = decltype(w)::value;
        const cudaError_t e = cudaFuncSetAttribute(
            (rt_prefill_moe_w2_p24a_kernel<false, false, false, false, P24aRawTx, true, false, false, I>),
            cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        return e != cudaSuccess ? e : cudaFuncSetAttribute(
            (rt_prefill_moe_w2_p24a_kernel<true, false, false, false, P24aRawTx, false, false, false, I>),
            cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    });
}

// The first half of a wave. It reads neither `shared`, `out` and `band` nor the tiles and the tickets.
inline cudaError_t launch_tp2_wave_w1w3(const Tp2WaveLaunch& w, cudaStream_t stream) {
    namespace tma = ds41::tp2_prefill_tma;
    const uint8_t no_stack[128]{};
    ds41::prefill_w1w3_p24d::launch_prefill_moe_w1w3_p24d(
        w.act_fp8, w.act_scale, w.expert_rows, w.pair_rw, w.expert_offs, w.active_exp, w.num_active,
        w.work_items, w.num_work, w.work_cap, w.M,
        w.table->w1, w.table->s1, nullptr, w.table->w3, w.table->s3, nullptr, no_stack, no_stack, false,
        w.inter_fp8, w.inter_scale, ds41::kHiddenSize, w.inter, stream, nullptr, 0, 0, -2, false, false, -1, false, true,
        tma::w1w3_blocks(w.pairs, w.experts, w.inter));
    return cudaGetLastError();
}

// W1/W3, then W2 into the output.
inline cudaError_t launch_tp2_prefill_wave_tma(const Tp2WaveLaunch& w, cudaStream_t stream) {
    namespace tma = ds41::tp2_prefill_tma;
    if (const cudaError_t e = launch_tp2_wave_w1w3(w, stream); e != cudaSuccess) return e;
    return with_tp2_wave_width(w.inter, [&](auto width) {
        constexpr int I = decltype(width)::value;
        if (w.only) {
            // Every slot of a row is here: accumulate a few bands at a time in the L2-resident band buffer.
            launch_tp2_wave_w2<false, true, I>(w, w.band, ds41::prefill_p16b::w2_accumulator_tiles(w.M), stream);
        } else {
            launch_tp2_wave_w2<true, false, I>(w, w.out, tma::kW2Bands, stream);
        }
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
