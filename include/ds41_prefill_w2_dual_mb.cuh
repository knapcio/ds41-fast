#pragma once

// Included next to P24A inside ds41::runtime's kernel namespace.
// The partitioned CSR has a separate [A | B] split for *each* expert.
// Never use Ma * top_k as the base of B in the W1W3 activation slab.
struct DualW2Input {
    const uint8_t* fp8;
    const uint8_t* scale;
    const int32_t* tokens;
    const uint8_t* slots;

    __device__ DualW2Input at(int pair) const {
        return {fp8 + pair * 576, scale + pair * 18, tokens + pair, slots + pair};
    }
};

struct DualW2Weights {
    const uint8_t* const* fp4;
    const uint8_t* const* scale;
    const uint32_t* const* offsets;
};

// One CTA owns an entire (expert, 128 columns), even for a very hot
// expert. Keep all 18 K32 weight blocks in shared memory across M tiles.
// Scratch is indexed by (local token, slot, column). No CTA polls another.
__global__ __launch_bounds__(256) void rt_dual_mb_w2_pairs(
    DualW2Input input, DualW2Weights weights,
    const int32_t* starts, const int32_t* mids, const int32_t* active,
    int ma, int col0, float* pairs_a, int stride_a, float* pairs_b, int stride_b
) {
    constexpr int T = ds41::prefill_dual_mb::kTile;
    static_assert(T == 128 && kTopK == 6 && kHiddenSize == 5120);
    const int ei = blockIdx.x;
    const int begin = starts[ei], end = starts[ei + 1];
    if (begin == end) return; // scan_ab pads inactive offsets with the final count
    const int e = active[ei], mid = mids[ei], count_a = mid - begin;
    const DualW2Input a = input.at(begin), b = input.at(mid);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int wn = (warp & 3) * 32, wm = (warp >> 2) * 64;
    const int tile_col = blockIdx.y * T;
    const int col = col0 + tile_col;
    extern __shared__ uint4 dual_smem[];
    uint4* const w = dual_smem;
    uint4* const x = w + T * 18;
    __shared__ uint32_t sw[5][T], sx[5][T];
    __shared__ int scatter[T];
    const uint64_t ef = dev_evict_first_pol();
    const uint4* const src = reinterpret_cast<const uint4*>(weights.fp4[e]) + col * 18;
    // 9 aligned 16-byte copies per thread. Physical layout [K32, N].
    // Use plain cp.async.cg (no L2::cache_hint) to avoid sm_121a nvcc odd-UR descriptor miscompile.
    #pragma unroll
    for (int i = tid; i < T * 18; i += 256) {
        dev_cp_async_16b(w + (i % 18) * T + i / 18, src + i);
    }
    dev_cp_async_commit();
    if (tid < T) {
        ds41::decode_moe_opt::detail::decode_row_scales_k<18>(
            weights.scale[e], weights.offsets ? weights.offsets[e] : nullptr,
            col + tid, kHiddenSize, sw[0][tid], sw[1][tid], sw[2][tid], sw[3][tid], sw[4][tid]);
    }

    for (int m = 0; m < end - begin; m += T) {
        const int valid = min(T, end - begin - m);
        auto copy_x = [&](int stage, int ks) {
            const int r0 = tid >> 3, v = tid & 7;
            #pragma unroll
            for (int r = r0; r < T; r += 32) {
                if (ks == 4 && v >= 4) continue;
                uint4* dst = x + stage * T * 8 + r * 8 + (v ^ (r & 7));
                if (r < valid) {
                    const int j = m + r;
                    const uint8_t* p = j < count_a ? a.fp8 + j * 576 : b.fp8 + (j - count_a) * 576;
                    dev_cp_async_16b(dst, p + ks * 128 + v * 16);
                } else {
                    *dst = make_uint4(0, 0, 0, 0);
                }
            }
            dev_cp_async_commit();
        };
        copy_x(0, 0);
        if (tid < T) {
            const int j = m + tid;
            const bool in_b = j >= count_a;
            const int row = in_b ? j - count_a : j;
            const DualW2Input half = in_b ? b : a;
            if (tid < valid) {
                const int tok = half.tokens[row] - (in_b ? ma : 0);
                scatter[tid] = tok * kTopK + half.slots[row];
            }
            #pragma unroll
            for (int s = 0; s < 5; ++s) {
                uint32_t sc = 0x7f7f7f7fu;
                if (tid < valid) {
                    const uint16_t* p = reinterpret_cast<const uint16_t*>(half.scale + row * 18 + s * 4);
                    sc = uint32_t(p[0]) | ((s == 4 ? 0x7f7fu : uint32_t(p[1])) << 16);
                }
                sx[s][tid] = sc;
            }
        }
        float4 acc[4][4] = {};
        const int nmi = min(4, max(0, (valid - wm + 15) / 16));
        #pragma unroll
        for (int ks = 0; ks < 5; ++ks) {
            dev_cp_async_wait0();
            __syncthreads();
            if (ks < 4) copy_x((ks + 1) & 1, ks + 1);
            if (!nmi) continue;
            auto mma = [&](auto bid) {
                constexpr int k = decltype(bid)::value;
                uint32_t lo[4], hi[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c = wn + ni * 8 + g;
                    const auto* p = reinterpret_cast<const uint16_t*>(w + (ks * 4 + k) * T + c);
                    dev_expand_8fp4_to_mxf8f6f4_b(__byte_perm(p[t], p[t + 4], 0x5410), lo[ni], hi[ni]);
                }
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    if (mi >= nmi) continue;
                    const int r = wm + mi * 16;
                    const int ar = r + (lane & 15);
                    uint32_t x0, x1, x2, x3;
                    dev_ldmatrix_x4(x0, x1, x2, x3, x + (ks & 1) * T * 8 + ar * 8 +
                                    ((k * 2 + (lane >> 4)) ^ (ar & 7)));
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        float4& d = acc[mi][ni];
                        dev_mma_m16n8k32_e4m3_e2m1_bid<k>(
                            d.x, d.y, d.z, d.w, x0, x1, x2, x3, lo[ni], hi[ni],
                            sx[ks][r + g + (t & 1) * 8], sw[ks][wn + ni * 8 + g]);
                    }
                }
            };
            mma(std::integral_constant<int, 0>{});
            mma(std::integral_constant<int, 1>{});
            if (ks < 4) {
                mma(std::integral_constant<int, 2>{});
                mma(std::integral_constant<int, 3>{});
            }
        }
        // Reuse the two activation stages as a 64x128 FP32 transpose buffer.
        // Each warp drains a full row, including when a tile straddles mid.
        float* tmp = reinterpret_cast<float*>(x);
        for (int base = 0; base < valid; base += 64) {
            __syncthreads();
            if (wm == base) {
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int r = mi * 16 + g;
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int c = (wn + ni * 8 + t * 2) ^ ((r & 7) * 4);
                        const float4 d = acc[mi][ni];
                        *reinterpret_cast<float2*>(tmp + r * T + c) = make_float2(d.x, d.y);
                        *reinterpret_cast<float2*>(tmp + (r + 8) * T + c) = make_float2(d.z, d.w);
                    }
                }
            }
            __syncthreads();
            for (int r = warp; r < min(64, valid - base); r += 8) {
                const bool in_b = m + base + r >= count_a;
                float* dst = (in_b ? pairs_b : pairs_a) + tile_col +
                             scatter[base + r] * (in_b ? stride_b : stride_a);
                reinterpret_cast<float4*>(dst)[lane] =
                    reinterpret_cast<float4*>(tmp + r * T)[lane ^ (r & 7)];
            }
        }
        __syncthreads();
    }
}

// One writer per output float4. Kernel order replaces all per-slot waits.
// In particular, without a shared expert, preserve the sign of slot zero.
__global__ void rt_dual_mb_w2_reduce(
    const float* pairs, const float* shared, int rows, int cols, int band_offset,
    int global_col, int token_base, float* local,
    const ds41::comm::GpuRingDevState* ring, uint32_t desc,
    ds41::prefill_p16b::W2DirectMrBandPlan wire
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * (cols / 4)) return;
    const int tok = i / (cols / 4), c = i * 4 - tok * cols;
    const float* p = pairs + tok * kTopK * cols + c;
    auto add = [](float4 x, float4 y) {
        return make_float4(__fadd_rn(x.x, y.x), __fadd_rn(x.y, y.y),
                           __fadd_rn(x.z, y.z), __fadd_rn(x.w, y.w));
    };
    const float4* sh = shared ? reinterpret_cast<const float4*>(shared + tok * kHiddenSize + global_col + c)
                              : nullptr;
    const auto v = ds41::prefill_dual_mb::ordered_sum(reinterpret_cast<const float4*>(p), cols / 4, sh, add);
    // Only the reservation descriptor is immutable until this producer
    // completes. The comm stream can update fault_cached for the prior band.
    const auto& tx = ring->direct_tx_slot[desc % ds41::comm::kGpuDirectRingSlots];
    const auto d = ds41::prefill_p16b::w2_direct_mr_map_token(
        token_base + tok, tx.self_rank, wire.q_rows, wire.band_cols, band_offset + c,
        wire.split_m_a, wire.split_ma_sp, wire.split_mb_sp);
    if (!tx.ok || !tx.tx_base) return;
    float* dest = d.peer_k < 0 ? local : tx.tx_base + d.peer_k * wire.q_elems;
    dev_st_f4_cg_pol(reinterpret_cast<float4*>(dest + d.elem_off), v, dev_evict_first_pol());
}

// Both production and the stand-alone test run this exact band producer.
// For separate descriptors only A is finalized in the first transaction.
// B retains its private planes until A signals and B has send credit.
inline cudaError_t launch_dual_mb_w2(
    const ds41::prefill_dual_mb::Plan& p, int i, int ma, int mb,
    DualW2Input input, DualW2Weights weights,
    const int32_t* starts, const int32_t* mids, const int32_t* active,
    const float* shared, float* scratch, float* out,
    const ds41::comm::GpuRingDevState* ring, cudaStream_t stream
) {
    namespace dual = ds41::prefill_dual_mb;
    const auto& wire = p.wire(i);
    const int width = wire.band_cols, col = p.band(i) * width;
    float* const b = out + p.local_elems;
    float* const local = out + p.local_offset(i);
    if (!p.is_b(i)) {
        for (int off = 0; off < width; off += p.a_cols) {
            const int n = std::min(p.a_cols, width - off);
            rt_dual_mb_w2_pairs<<<dim3(kNumRoutedExperts, n / dual::kTile), 256, dual::kSmem, stream>>>(
                input, weights, starts, mids, active, ma, col + off, scratch, n, b + off, width);
            rt_dual_mb_w2_reduce<<<(ma * (n / 4) + 255) / 256, 256, 0, stream>>>(
                scratch, shared, ma, n, off, col + off, 0, local, ring, i, wire);
        }
    }
    if (!p.separate || p.is_b(i)) {
        rt_dual_mb_w2_reduce<<<(mb * (width / 4) + 255) / 256, 256, 0, stream>>>(
            b, shared ? shared + ma * kHiddenSize : nullptr, mb, width, 0, col,
            p.separate ? 0 : ma, local, ring, i, wire);
    }
    return cudaGetLastError();
}

// One or two persistent grids per pair of wire bands. No range rebuilds,
// pair planes or output copies. The CSR scan has already made the exact
// tile table used by the unified W1W3 fallback (independent of P24D work).
inline cudaError_t launch_p24a_dual_mb(
    const ds41::prefill_dual_mb::Plan& p, int i, int ma, int blocks,
    DualW2Input input, DualW2Weights weights,
    const int32_t* starts, const int32_t* active, const int32_t* tile_ei,
    const int32_t* tile_moff, const int32_t* num_tiles, const float* shared,
    float* scratch, uint32_t* tickets, float* local, uint32_t* counters,
    const ds41::comm::GpuRingDevState* ring, bool discard, cudaStream_t stream,
    bool force_cyclic = false, // GPU benchmark control for the width-only comparison
    const int32_t* ends = nullptr, int tok_sub = 0, int m_est_override = 0
) {
    if (!p.valid || !p.native_p24a || i < 0 || i >= p.transfers() || p.is_b(i) || !ring)
        return cudaErrorInvalidValue;
    const int col = p.band(i) * p.a.band_cols;
    const bool range_slice = (ends != nullptr) || (tok_sub != 0);
    auto launch = [&](auto tag, auto single, auto sliced) {
        constexpr bool one = decltype(single)::value;
        const int grids = one ? p.grids_per_pair() : 1;
        for (int j = 0; j < grids; ++j) {
            rt_prefill_moe_w2_p24a_kernel<decltype(tag)::value, false, true, one, P24aRawTx, false, false, decltype(sliced)::value>
                <<<blocks, 512, 65536, stream>>>(
                    input.fp8, input.scale, input.tokens, input.slots,
                    starts, active, tile_ei, tile_moff, num_tiles,
                    weights.fp4, weights.scale, weights.offsets,
                    shared, scratch, tickets, local + p.local_offset(i), counters + p.band(i) * grids + j,
                    kHiddenSize, col / 256 + j, one ? 1 : p.a.tiles_per_band, p.a.band_cols, col, false,
                    p.a_cols / 256, ring, i, p.a.q_rows, ma, 0, p.b.q_rows,
                    ends, tok_sub, m_est_override, -1, 0, nullptr, nullptr, nullptr, nullptr, 0,
                    p.local_offset(i + 1) - p.local_offset(i));
            const auto err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
        return cudaSuccess;
    };
    auto dispatch_slice = [&](auto tag, auto single) {
        return range_slice ? launch(tag, single, std::true_type{}) : launch(tag, single, std::false_type{});
    };
    auto dispatch = [&](auto tag) {
        return p.independent_sweeps() && !force_cyclic
            ? dispatch_slice(tag, std::true_type{}) : dispatch_slice(tag, std::false_type{});
    };
    return discard ? dispatch(std::true_type{}) : dispatch(std::false_type{});
}
