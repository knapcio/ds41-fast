// Compile-only check of the CUDA half of ds41_tp2_split_moe.cuh and ds41_nvme_router_pred.cuh
// (`make cuda-check-offload`, no GPU needed).
//
// The host tests build without __CUDACC__, so they see neither the kernels nor the launchers. This unit instantiates
// every width-dependent launcher and its kernels the way the runtime calls them: the expert width and the slot offsets
// come from the geometry of the world size. A launcher that falls back to a two-rank width does not compile here.

#include "ds41_nvme_offload_spec.hpp"
#include "ds41_nvme_router_pred.cuh"
#include "ds41_tp2_split_moe.cuh"

namespace sp = ds41::tp2_split_moe;

cudaError_t offload_cuda_smoke(int world_size, cudaStream_t stream) {
    const auto spec = ds41::tp::NvmeOffloadSpec::for_world(world_size);
    const int H = spec.hidden, I = spec.inter_per_rank, M = 8, sm = 48;

    const uint8_t* u8 = nullptr;
    const int32_t* i32 = nullptr;
    const uint32_t* u32 = nullptr;
    const float* f32 = nullptr;
    const uint64_t* u64 = nullptr;
    const uint8_t* const* ptrs = nullptr;
    const uint32_t* const* offs = nullptr;
    const CUtensorMap* tmaps = nullptr;
    uint8_t* u8_out = nullptr;
    int32_t* i32_out = nullptr;
    uint32_t* u32_out = nullptr;
    float* f32_out = nullptr;
    const uint8_t** ptrs_out = nullptr;
    const uint32_t** offs_out = nullptr;
    CUtensorMap* tmaps_out = nullptr;
    ds41::tp2::Tp2DoorbellAbi* db = nullptr;

    const cudaError_t rcs[] = {
        sp::launch_tp2_decode_phase_a_hot(u8, u8, i32, f32, u8, i32, i32, i32, i32, ptrs, ptrs, offs, ptrs, ptrs, offs,
                                          ptrs, ptrs, offs, u8_out, u8_out, f32_out, u32_out, M, H, I, sm, stream),
        sp::launch_tp2_decode_phase_a_hot_slots(u8, u8, i32, f32, u8, i32, i32, i32, i32, ptrs, u8_out, u8_out, f32_out,
                                                u32_out, M, H, I, sm, stream),
        sp::launch_tp2_decode_phase_b_cold(u8, u8, i32, f32, u8, i32, i32, i32, i32, ptrs, u8_out, u8_out, f32_out,
                                           u32_out, M, H, I, sm, stream),
        sp::launch_tp2_decode_phase_b_cold_pipelined(u8, u8, i32, f32, u8, i32, i32, i32, i32_out, ptrs, u8_out, u8_out,
                                                     f32_out, u32_out, db, u64, u32, u32_out, M, H, I, sm, stream),
        sp::launch_tp2_prefill_w1w3_slots(u8, u8, i32, f32, i32, i32, i32, i32, ptrs, u8_out, u8_out, u32_out, M, H, I,
                                          sm, stream),
        sp::launch_tp2_prefill_w2_tile_slots(u8, u8, i32, u8, i32, i32, i32, i32, ptrs, f32_out, u32_out, M, H, I, sm,
                                             stream, true, false, u32_out, 0, 0, spec.off_w2, spec.off_s2),
        sp::launch_tp2_prefill_w2_wave_accum_slots(u8, u8, i32, i32, 1, ptrs, i32, u8, f32, f32_out, M, H, I, sm,
                                                   stream),
        sp::launch_tp2_prefill_patch_expert_tables(ptrs, ptrs, offs, ptrs, ptrs, offs, ptrs, ptrs, offs, tmaps, tmaps,
                                                   tmaps, tmaps, ptrs, i32, nullptr, ptrs_out, ptrs_out, offs_out,
                                                   ptrs_out, ptrs_out, offs_out, ptrs_out, ptrs_out, offs_out,
                                                   tmaps_out, tmaps_out, tmaps_out, tmaps_out, I, stream),
        ds41::router_pred::launch_nvme_predict_next_layer_cold(nullptr, nullptr, f32, 0u, ptrs, u64, db, f32_out, 3, M,
                                                               I, ds41::router_pred::kMaxCandidates, stream),
    };
    for (cudaError_t rc : rcs) {
        if (rc != cudaSuccess) return rc;
    }
    sp::Tp2PhysicalSlotTmaBank bank{};
    return bank.init(ptrs, 0, H, I) ? cudaSuccess : cudaErrorInvalidValue;
}
