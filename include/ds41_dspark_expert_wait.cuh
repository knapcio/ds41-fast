#pragma once
// The GPU side of ds41_dspark_expert_cache.hpp: one block between the router and the experts of a draft layer.

#include "ds41_decode_fused.cuh"
#include "ds41_dspark_expert_cache.hpp"
#include "ds41_tp2_doorbell_abi.hpp"

namespace ds41::dspark_expert_cache {

// The host gives up after DsparkExpertStore::kReadLimitMs. This is for a host that does not answer at all.
inline constexpr uint64_t kWaitLimitNs = 20000000000ull;

__device__ __forceinline__ uint64_t dspark_wait_clock_ns() {
    uint64_t ns = 0u;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns;
}

// After a fault the step fails and its draft is dropped, but the kernels behind this one still run. The drive may be writing
// into any slot then, so from that call on every expert a layer uses points to zeros, and nothing is requested any more.
template <bool PDL>
__global__ void __launch_bounds__(kExperts, 1) dspark_expert_wait_kernel(
    DsparkExpertWait w, const int32_t* __restrict__ active_exp, const int32_t* __restrict__ num_active) {
    __shared__ uint32_t sm_miss[kExperts / 32];
    __shared__ uint32_t sm_evict[kLayers][kExperts / 32];
    __shared__ uint32_t sm_at[kParts][kExperts];
    __shared__ uint32_t sm_fault;
    const int t = static_cast<int>(threadIdx.x);

    if (t < kExperts / 32) sm_miss[t] = 0u;
    ds41::decode_fused::detail::pdl_wait<PDL>();
    ds41::decode_fused::detail::pdl_launch_dependents<PDL>(); // the next kernel only loads the shared expert before its own wait
    const uint32_t call = static_cast<uint32_t>(w.d_state[0]) + 1u;
    const bool     dead = w.d_state[2] != 0u;
    __syncthreads();

    const int e = t < *num_active ? active_exp[t] : -1;
    const auto use_zeros = [&] {
        if (e >= 0) for (int k = 0; k < kParts; ++k) w.d_weight[k][w.layer][e] = w.zero;
    };
    if (dead) {
        use_zeros();
        return;
    }
    const bool miss = e >= 0 && w.d_weight[0][w.layer][e] == nullptr;
    if (e >= 0) w.page->last_call[w.layer][e] = call;
    if (miss) atomicOr(&sm_miss[e >> 5], 1u << (e & 31));
    if (t == 0) {
        w.d_state[0] = call;
        w.page->live = call;
    }
    if (!__syncthreads_or(miss)) return;

    ds41::tp2::abi_dev_fence_acq_rel_sys(); // the stamps of this call are out before the request
    __syncthreads();
    if (t == 0) {
        DsparkExpertPage* const p = w.page;
        uint32_t fault = ds41::tp2::abi_dev_ld_acquire_sys_u32(&p->fault);
        if (fault == kFaultNone) {
            const uint64_t seq = ++w.d_state[1];
            for (int i = 0; i < kWords; ++i) p->miss[i] = sm_miss[2 * i] | (static_cast<uint64_t>(sm_miss[2 * i + 1]) << 32);
            p->call  = call;
            p->layer = static_cast<uint32_t>(w.layer);
            ds41::tp2::abi_dev_st_release_sys_u64(&p->req_seq, seq);
            const uint64_t since = dspark_wait_clock_ns();
            while (fault == kFaultNone && ds41::tp2::abi_dev_ld_acquire_sys_u64(&p->done_seq) < seq) {
                fault = ds41::tp2::abi_dev_ld_acquire_sys_u32(&p->fault);
                if (fault != kFaultNone) break;
                if (dspark_wait_clock_ns() - since > kWaitLimitNs) { fault = kFaultTimeout; break; }
                __nanosleep(64u);
            }
            if (fault == kFaultNone) fault = ds41::tp2::abi_dev_ld_acquire_sys_u32(&p->fault);
        }
        sm_fault = fault;
        if (fault != kFaultNone) {
            w.d_state[2] = fault;
            p->gpu_fault = fault; // the host stops as well
        } else {
            for (int l = 0; l < kLayers; ++l) for (int i = 0; i < kWords; ++i) {
                const uint64_t v = p->evict[l][i];
                sm_evict[l][2 * i]     = static_cast<uint32_t>(v);
                sm_evict[l][2 * i + 1] = static_cast<uint32_t>(v >> 32);
            }
            for (int i = 0; i < kExperts / 32; ++i) for (uint32_t m = sm_miss[i]; m != 0u; m &= m - 1u) {
                const int x = i * 32 + __ffs(static_cast<int>(m)) - 1;
                for (int k = 0; k < kParts; ++k) sm_at[k][x] = p->at[k][x];
            }
        }
    }
    __syncthreads();
    if (sm_fault != kFaultNone) {
        use_zeros();
        return;
    }
    for (int l = 0; l < kLayers; ++l) if ((sm_evict[l][t >> 5] >> (t & 31)) & 1u) w.d_weight[0][l][t] = nullptr;
    if ((sm_miss[t >> 5] >> (t & 31)) & 1u) {
        for (int k = 0; k < kParts; ++k) w.d_weight[k][w.layer][t] = w.pool + sm_at[k][t] * kUnit;
    }
}

inline cudaError_t launch_dspark_expert_wait(const DsparkExpertWait& w, const int32_t* active_exp, const int32_t* num_active,
                                             bool pdl, cudaStream_t stream) {
    if (!w.active()) return cudaSuccess;
    using ds41::decode_fused::detail::launch_pdl_kernel;
    return pdl ? launch_pdl_kernel<true>(dim3(1), dim3(kExperts), 0, stream, dspark_expert_wait_kernel<true>, w, active_exp, num_active)
               : launch_pdl_kernel<false>(dim3(1), dim3(kExperts), 0, stream, dspark_expert_wait_kernel<false>, w, active_exp, num_active);
}

} // namespace ds41::dspark_expert_cache
