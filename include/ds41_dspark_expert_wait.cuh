#pragma once
// The GPU side of ds41_dspark_expert_cache.hpp: one block between the router and the experts of a draft layer.

#include "ds41_decode_fused.cuh"
#include "ds41_dspark_expert_cache.hpp"
#include "ds41_tp2_doorbell_abi.hpp"

namespace ds41::dspark_expert_cache {

inline constexpr uint32_t kMaxSpins = 200000000u; // about 13 s at 64 ns a turn, as the main model

template <bool PDL>
__global__ void __launch_bounds__(kExperts, 1) dspark_expert_wait_kernel(
    DsparkExpertWait w, const int32_t* __restrict__ active_exp, const int32_t* __restrict__ num_active) {
    __shared__ uint32_t sm_miss[kExperts / 32];
    __shared__ uint32_t sm_evict[kLayers][kExperts / 32];
    __shared__ uint16_t sm_slot[kExperts];
    const int t = static_cast<int>(threadIdx.x);

    if (t < kExperts / 32) sm_miss[t] = 0u;
    ds41::decode_fused::detail::pdl_wait<PDL>();
    ds41::decode_fused::detail::pdl_launch_dependents<PDL>(); // the next kernel only loads the shared expert before its own wait
    const uint32_t call = static_cast<uint32_t>(w.d_state[0]) + 1u;
    __syncthreads();

    const int  e    = t < *num_active ? active_exp[t] : -1;
    const bool miss = e >= 0 && w.d_w1[w.layer][e] == nullptr;
    if (e >= 0) w.page->last_call[w.layer][e] = call;
    if (miss) atomicOr(&sm_miss[e >> 5], 1u << (e & 31));
    if (t == 0) w.d_state[0] = call;
    if (!__syncthreads_or(miss)) return;

    ds41::tp2::abi_dev_fence_acq_rel_sys(); // the stamps of this call are out before the request
    __syncthreads();
    if (t == 0) {
        DsparkExpertPage* const p = w.page;
        const uint64_t seq = ++w.d_state[1];
        for (int i = 0; i < kWords; ++i) p->miss[i] = sm_miss[2 * i] | (static_cast<uint64_t>(sm_miss[2 * i + 1]) << 32);
        p->call  = call;
        p->layer = static_cast<uint32_t>(w.layer);
        ds41::tp2::abi_dev_st_release_sys_u64(&p->req_seq, seq);
        uint32_t fault = kFaultNone;
        for (uint32_t spins = 0u; ds41::tp2::abi_dev_ld_acquire_sys_u64(&p->done_seq) < seq;) {
            fault = ds41::tp2::abi_dev_ld_acquire_sys_u32(&p->fault);
            if (fault != kFaultNone) break;
            if (++spins >= kMaxSpins) { fault = kFaultTimeout; break; }
            __nanosleep(64u);
        }
        if (fault == kFaultNone) fault = ds41::tp2::abi_dev_ld_acquire_sys_u32(&p->fault);
        for (int l = 0; l < kLayers; ++l) for (int i = 0; i < kWords; ++i) {
            const uint64_t v = fault == kFaultNone ? p->evict[l][i] : 0ull;
            sm_evict[l][2 * i]     = static_cast<uint32_t>(v);
            sm_evict[l][2 * i + 1] = static_cast<uint32_t>(v >> 32);
        }
        for (int i = 0; i < kExperts / 32; ++i) for (uint32_t m = sm_miss[i]; m != 0u; m &= m - 1u) {
            const int x = i * 32 + __ffs(static_cast<int>(m)) - 1;
            // After a fault the step fails. Slot 0 only keeps the kernels behind this one from reading address 0.
            sm_slot[x] = fault == kFaultNone ? p->slot[x] : uint16_t{0};
        }
        if (fault != kFaultNone) *w.d_fault |= fault;
    }
    __syncthreads();
    for (int l = 0; l < kLayers; ++l) if ((sm_evict[l][t >> 5] >> (t & 31)) & 1u) w.d_w1[l][t] = nullptr;
    if ((sm_miss[t >> 5] >> (t & 31)) & 1u) {
        const uint8_t* const s = w.slot_base + static_cast<uint64_t>(sm_slot[t]) * w.slot_bytes;
        w.d_w1[w.layer][t] = s;
        w.d_w3[w.layer][t] = s + w.off_w3;
        w.d_w2[w.layer][t] = s + w.off_w2;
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
