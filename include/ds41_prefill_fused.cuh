#pragma once

// Included in the runtime kernel namespace after dev_load_dense_elem and P24A.
// Same raw scores and bias as rt_router_topk6_canonical_kernel. Four independent
// rows per block, one warp per row. Only for the packed CQSP encoder path.
__global__ void rt_prefill_p39e_router_packed_kernel(
    const float* __restrict__ scores, const void* __restrict__ bias, uint32_t dtype,
    int32_t* __restrict__ ids, float* __restrict__ weights, int rows,
    uint8_t* __restrict__ packed
) {
    constexpr unsigned mask = 0xffffffffu;
    constexpr int per_lane = kNumRoutedExperts / 32;
    static_assert(kNumRoutedExperts == 384 && kTopK == 6);
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;

    unsigned keys[per_lane];
    float raw[per_lane];
    #pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        const int e = i * 32 + lane;
        raw[i] = scores[row * kNumRoutedExperts + e];
        const float score = raw[i] + dev_load_dense_elem(bias, dtype, e);
        keys[i] = p39e::router_key(score, __float_as_uint(score));
    }

    int id = p39e::missing_expert;
    float value = 0.0f;
    double denom = 1e-20;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        unsigned best = 0u;
        int local_id = p39e::missing_expert;
        float local_raw = 0.0f;
        #pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            // Ascending IDs within the lane, so the first equal key wins.
            if (keys[i] > best) {
                best = keys[i];
                local_id = i * 32 + lane;
                local_raw = raw[i];
            }
        }
        const unsigned peak = __reduce_max_sync(mask, best);
        const int winner = __reduce_min_sync(mask, best == peak ? local_id : p39e::missing_expert);
        const float r = __shfl_sync(mask, local_raw, winner & 31);
        #pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            if (winner == i * 32 + lane) keys[i] = 0u;
        }
        // Keep the original FP64 addition order, before sorting by ID.
        if (lane == 0) denom += static_cast<double>(r);
        if (lane == k) {
            id = winner;
            value = r;
        }
    }

    denom = __shfl_sync(mask, denom, 0);
    const bool invalid = lane < kTopK && ds41::router_guard::repair_lanes(id, denom, lane, row);
    int slot = 0;
    #pragma unroll
    for (int i = 0; i < kTopK; ++i) {
        slot += p39e::precedes(id, lane, __shfl_sync(mask, id, i), i);
    }
    if (lane < kTopK) {
        const float w = invalid ? 0.0f : static_cast<float>(
            (static_cast<double>(value) / denom) * static_cast<double>(kRoutedScalingFactor));
        ids[row * kTopK + slot] = id;
        weights[row * kTopK + slot] = w;
        uint8_t* dst = packed + static_cast<size_t>(row) * ds41::prefill_p21b::kMoeAgRowBytes;
        reinterpret_cast<int32_t*>(dst + ds41::prefill_p21b::kMoeAgEidsOffset)[slot] = id;
        reinterpret_cast<float*>(dst + ds41::prefill_p21b::kMoeAgRwOffset)[slot] = w;
    }
}
