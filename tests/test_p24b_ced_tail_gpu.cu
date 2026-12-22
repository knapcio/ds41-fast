// ============================================================================
// tests/test_p24b_ced_tail_gpu.cu — Pass 24B 4-Rank TP4 0-ULP End-to-End
//   GPU Verification Suite (Blackwell GB10 sm_121a)
//
// Exercises ALL 4 Pass 24B Pillars end-to-end across 4 in-process TP4 ranks
// with REAL sharded attention weights (`attn_sharded_in_pack=true`, distinct
// per-rank shards gathered via `ensure_dec_cqsp64_sharded_gathered`) and REAL
// 4-rank Producer-to-NIC Direct-MR W2 (`w2_direct_mr_enabled=true`):
//
//   Suite A — CED L20..L39 (`M = 4096`, `BINV = 0`):
//     BASE (`DEC_CQSP64=0, MHC_P21B=0, CED_W2_P24B=0`) vs
//     P24B (`DEC_CQSP64=1, MHC_P21B=1, CED_W2_P24B=1`)
//     -> Verifies 0 / 129,280 BIT DIFFS across ALL 4 ranks' logits + argmax,
//        AND verifies exact collective reductions (`wo_a2a`: -17, `idx_ag`: -4,
//        exposed `rs`: -2)!
//
//   Suite B — Odd-M `PF_4K` (`M = 4103`, `M % 4 = 3`, `BINV = 1`):
//     Runs BOTH L0..L3 (Mode 0: Pillar 4 5-band Direct-MR + Pillar 2 P21B mHC
//     vs legacy 10-band + legacy mHC) AND L20..L39 (CED with `DEC_CQSP64=1`,
//     `MHC_P21B=1`, `CED_W2_P24B=1`, odd `delta_sp_r > 0` & `pad_rank_mask != 0`)!
//     -> Verifies 0 / 129,280 BIT DIFFS across ALL 4 ranks' logits + argmax!
// ============================================================================

#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_ag_direct_mr.hpp"
#include "ds41_tp4_runtime.hpp"
#include "prefill_mock_agreement.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

#define CHECK_CUDA(expr)                                                            \
    do {                                                                            \
        cudaError_t _e = (expr);                                                    \
        if (_e != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(_e));                                   \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                       \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK FAIL %s:%d: %s\n", __FILE__, __LINE__,      \
                         (msg));                                                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

__global__ void fill_fp8_signed_k(uint8_t* ptr, size_t n, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = static_cast<uint8_t>((h & 0x80u) | (0x18u + (h & 0x2Fu)));
    }
}

__global__ void fill_u8_k(uint8_t* ptr, size_t n, uint32_t seed, uint8_t mask, uint8_t base) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = static_cast<uint8_t>(base + (h & mask));
    }
}

__global__ void fill_bf16_k(__nv_bfloat16* ptr, size_t n, uint32_t seed, float scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        float v = (static_cast<float>(static_cast<int>(h & 0xFFu) - 128) / 128.0f) * scale;
        ptr[i] = __float2bfloat16(v);
    }
}

__global__ void fill_bf16_const_k(__nv_bfloat16* ptr, size_t n, float val) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    __nv_bfloat16 bv = __float2bfloat16(val);
    for (size_t i = idx; i < n; i += stride) ptr[i] = bv;
}

__global__ void fill_f32_const_k(float* ptr, size_t n, float val) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) ptr[i] = val;
}

__global__ void fill_f32_full_k(float* ptr, size_t n, uint32_t seed, float scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h = (h ^ (h >> 16)) * 2246822519u;
        h ^= (h >> 13);
        int32_t sv = static_cast<int32_t>(h >> 8) - (1 << 23);
        ptr[i] = (static_cast<float>(sv) / static_cast<float>(1 << 23)) * scale;
    }
}

struct Arena {
    std::vector<void*> ptrs;
    void* alloc(size_t bytes) {
        void* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(bytes, 64u)));
        ptrs.push_back(p);
        return p;
    }
    template <typename T>
    T* upload(const std::vector<T>& v) {
        T* p = static_cast<T*>(alloc(v.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    ~Arena() {
        for (void* p : ptrs) cudaFree(p);
    }
};

// Build 4-rank sharded synthetic model: each rank r in 0..3 has distinct wq_b/wo_a/sink/expert shards!
void build_sharded_tp4_models(
    Arena& arena,
    std::array<ds41::runtime::Ds41ModelWeights, 4>& weights_all
) {
    const int H = ds41::kHiddenSize;
    const int H_local = ds41::kNumHeads / ds41::kWorldSize;
    const int o_groups_local = ds41::kOGroups / ds41::kWorldSize;
    const int I_rank = ds41::kMoeInterPerRank;
    const int V_local = ds41::kVocabSize / ds41::kWorldSize;
    const int E = ds41::kNumRoutedExperts;

    auto make_bf16 = [&](size_t elems, uint32_t seed, float scale) {
        auto* p = static_cast<__nv_bfloat16*>(arena.alloc(elems * sizeof(__nv_bfloat16)));
        fill_bf16_k<<<256, 256>>>(p, elems, seed, scale);
        return p;
    };
    auto make_bf16_ones = [&](size_t elems) {
        auto* p = static_cast<__nv_bfloat16*>(arena.alloc(elems * sizeof(__nv_bfloat16)));
        fill_bf16_const_k<<<64, 256>>>(p, elems, 1.0f);
        return p;
    };
    auto make_f32_const = [&](size_t elems, float v) {
        auto* p = static_cast<float*>(arena.alloc(elems * sizeof(float)));
        fill_f32_const_k<<<64, 256>>>(p, elems, v);
        return p;
    };
    auto make_f32_full = [&](size_t elems, uint32_t seed, float scale) {
        auto* p = static_cast<float*>(arena.alloc(elems * sizeof(float)));
        fill_f32_full_k<<<256, 256>>>(p, elems, seed, scale);
        return p;
    };
    auto make_fp8 = [&](int rows, int cols, uint32_t seed) -> ds41::runtime::Fp8WeightView {
        size_t w_sz = static_cast<size_t>(rows) * cols;
        size_t s_sz = static_cast<size_t>(rows / 32) * (cols / 32);
        auto* w = static_cast<uint8_t*>(arena.alloc(w_sz));
        auto* s = static_cast<uint8_t*>(arena.alloc(s_sz));
        fill_fp8_signed_k<<<256, 256>>>(w, w_sz, seed);
        fill_u8_k<<<64, 256>>>(s, s_sz, seed + 1, 0x03u, 118u);
        return {w, s, rows, cols};
    };

    // Replicated global embed + final_norm
    const int V_embed = 1024;
    auto* d_embed = make_bf16(static_cast<size_t>(V_embed) * H, 101u, 0.25f);
    auto* d_fnorm = make_bf16_ones(H);

    // Replicated layer templates (4 distinct patterns reused across layers)
    struct ReplTpl {
        ds41::runtime::Fp8WeightView wq_a, wkv, wo_b, idx_wq_b;
        float *hc_attn_fn, *hc_ffn_fn, *hc_scale, *hc_base, *gate_b;
        __nv_bfloat16 *norm_w, *q_norm, *kv_norm;
        __nv_bfloat16 *comp_wkv, *comp_norm, *comp_wgate, *idx_wk, *idx_knorm, *idx_wproj, *gate_w;
    };
    std::vector<ReplTpl> rtpls(4);
    for (int k = 0; k < 4; ++k) {
        uint32_t b = 10000u + static_cast<uint32_t>(k) * 500u;
        rtpls[k].wq_a = make_fp8(ds41::kQLoraRank, H, b + 1);
        rtpls[k].wkv  = make_fp8(ds41::kHeadDim, H, b + 3);
        rtpls[k].wo_b = make_fp8(H, 8192, b + 5); // Replicated full 8-group wo_b!
        rtpls[k].idx_wq_b  = make_fp8(ds41::kIndexHeads * ds41::kIndexHeadDim, ds41::kQLoraRank, b + 6);
        rtpls[k].hc_attn_fn = make_f32_full(static_cast<size_t>(24) * 4 * H, b + 10, 0.02f);
        rtpls[k].hc_ffn_fn  = make_f32_full(static_cast<size_t>(24) * 4 * H, b + 11, 0.02f);
        rtpls[k].hc_scale   = make_f32_const(3, 0.01f);
        rtpls[k].hc_base    = make_f32_const(24, 0.0f);
        rtpls[k].norm_w     = make_bf16_ones(H);
        rtpls[k].q_norm     = make_bf16_ones(ds41::kQLoraRank);
        rtpls[k].kv_norm    = make_bf16_ones(ds41::kHeadDim);
        rtpls[k].comp_wkv   = make_bf16(static_cast<size_t>(ds41::kHeadDim) * H, b + 13, 0.02f);
        rtpls[k].comp_norm  = make_bf16_ones(ds41::kHeadDim);
        rtpls[k].comp_wgate = make_bf16(static_cast<size_t>(ds41::kHeadDim) * H, b + 14, 0.02f);
        rtpls[k].idx_wk     = make_bf16(static_cast<size_t>(ds41::kIndexHeadDim) * ds41::kHeadDim, b + 15, 0.04f);
        rtpls[k].idx_knorm  = make_bf16_ones(ds41::kIndexHeadDim);
        rtpls[k].idx_wproj  = make_bf16(static_cast<size_t>(ds41::kIndexHeads) * H, b + 16, 0.04f);
        rtpls[k].gate_w     = make_bf16(static_cast<size_t>(E) * H, b + 17, 0.08f);
        rtpls[k].gate_b     = make_f32_full(E, b + 18, 0.02f);
    }

    const size_t w1_sz = static_cast<size_t>(I_rank) * (H / 2);
    const size_t s1_sz = static_cast<size_t>(I_rank) * (H / 32);
    const size_t w2_sz = static_cast<size_t>(H) * (I_rank / 2);
    const size_t s2_sz = static_cast<size_t>(H) * (I_rank / 32);
    std::vector<const uint32_t*> h_null(E, nullptr);
    const uint32_t** d_null = arena.upload(h_null);

    for (int r = 0; r < 4; ++r) {
        auto* d_head = make_bf16(static_cast<size_t>(V_local) * H, 202u + static_cast<uint32_t>(r) * 31u, 0.04f);
        weights_all[r].set_manual_global(
            r, 4,
            {d_embed, ds41::pack::DTYPE_BF16, V_embed, H},
            {d_fnorm, ds41::pack::DTYPE_BF16, H, 0},
            {d_head,  ds41::pack::DTYPE_BF16, V_local, H},
            r * V_local);

        // 8 distinct expert templates per rank (fast init, distinct per-rank shards!)
        constexpr int n_tpl = 8;
        std::vector<const uint8_t*> tw1(n_tpl), tw3(n_tpl), tw2(n_tpl), ts1(n_tpl), ts3(n_tpl), ts2(n_tpl);
        for (int t = 0; t < n_tpl; ++t) {
            auto* w1 = static_cast<uint8_t*>(arena.alloc(w1_sz));
            auto* w3 = static_cast<uint8_t*>(arena.alloc(w1_sz));
            auto* w2 = static_cast<uint8_t*>(arena.alloc(w2_sz));
            auto* s1 = static_cast<uint8_t*>(arena.alloc(s1_sz));
            auto* s3 = static_cast<uint8_t*>(arena.alloc(s1_sz));
            auto* s2 = static_cast<uint8_t*>(arena.alloc(s2_sz));
            uint32_t rs = static_cast<uint32_t>(r) * 97u + static_cast<uint32_t>(t) * 7u;
            fill_u8_k<<<128, 256>>>(w1, w1_sz, 3000u + rs, 0xFFu, 0u);
            fill_u8_k<<<128, 256>>>(w3, w1_sz, 4000u + rs, 0xFFu, 0u);
            fill_u8_k<<<128, 256>>>(w2, w2_sz, 5000u + rs, 0xFFu, 0u);
            fill_u8_k<<<32, 256>>>(s1, s1_sz, 6000u + rs, 0x03u, 118u);
            fill_u8_k<<<32, 256>>>(s3, s1_sz, 7000u + rs, 0x03u, 118u);
            fill_u8_k<<<32, 256>>>(s2, s2_sz, 8000u + rs, 0x03u, 118u);
            tw1[t] = w1; tw3[t] = w3; tw2[t] = w2; ts1[t] = s1; ts3[t] = s3; ts2[t] = s2;
        }
        std::vector<const uint8_t*> hw1(E), hw3(E), hw2(E), hs1(E), hs3(E), hs2(E);
        for (int e = 0; e < E; ++e) {
            hw1[e] = tw1[e % n_tpl]; hw3[e] = tw3[e % n_tpl]; hw2[e] = tw2[e % n_tpl];
            hs1[e] = ts1[e % n_tpl]; hs3[e] = ts3[e % n_tpl]; hs2[e] = ts2[e % n_tpl];
        }
        ds41::runtime::Mxfp4ExpertTable exp{};
        exp.d_w1_ptrs = arena.upload(hw1); exp.d_w3_ptrs = arena.upload(hw3); exp.d_w2_ptrs = arena.upload(hw2);
        exp.d_s1_ptrs = arena.upload(hs1); exp.d_s3_ptrs = arena.upload(hs3); exp.d_s2_ptrs = arena.upload(hs2);
        exp.d_s1_offs = d_null; exp.d_s3_offs = d_null; exp.d_s2_offs = d_null;
        exp.num_experts = E; exp.inter_per_rank = I_rank;

        // Per-rank sharded attention & shared MLP templates (4 distinct patterns)
        struct ShardTpl {
            ds41::runtime::Fp8WeightView wq_b, wo_a, shared_w1, shared_w3, shared_w2;
            __nv_bfloat16* sink;
        };
        std::vector<ShardTpl> stpls(4);
        for (int k = 0; k < 4; ++k) {
            uint32_t b = 10000u + static_cast<uint32_t>(k) * 500u + static_cast<uint32_t>(r) * 19u;
            stpls[k].wq_b      = make_fp8(H_local * ds41::kHeadDim, ds41::kQLoraRank, b + 2);
            stpls[k].wo_a      = make_fp8(o_groups_local * ds41::kOLoraRank, 4096, b + 4);
            stpls[k].shared_w1 = make_fp8(I_rank, H, b + 7);
            stpls[k].shared_w3 = make_fp8(I_rank, H, b + 8);
            stpls[k].shared_w2 = make_fp8(H, I_rank, b + 9);
            stpls[k].sink      = make_bf16(H_local, b + 12, 0.25f);
        }

        for (int L = 0; L < ds41::kNumLayers; ++L) {
            const auto& rt = rtpls[L & 3];
            const auto& st = stpls[L & 3];
            ds41::runtime::LayerWeights lw{};
            lw.layer_id = L;
            lw.bound = true;
            lw.attn_sharded_in_pack = true;
            lw.hc_attn_fn    = {rt.hc_attn_fn, ds41::pack::DTYPE_F32, 24, 4 * H};
            lw.hc_attn_scale = {rt.hc_scale,   ds41::pack::DTYPE_F32, 3, 0};
            lw.hc_attn_base  = {rt.hc_base,    ds41::pack::DTYPE_F32, 24, 0};
            lw.hc_ffn_fn     = {rt.hc_ffn_fn,  ds41::pack::DTYPE_F32, 24, 4 * H};
            lw.hc_ffn_scale  = {rt.hc_scale,   ds41::pack::DTYPE_F32, 3, 0};
            lw.hc_ffn_base   = {rt.hc_base,    ds41::pack::DTYPE_F32, 24, 0};
            lw.attn_norm     = {rt.norm_w,     ds41::pack::DTYPE_BF16, H, 0};
            lw.ffn_norm      = {rt.norm_w,     ds41::pack::DTYPE_BF16, H, 0};
            lw.q_norm        = {rt.q_norm,     ds41::pack::DTYPE_BF16, ds41::kQLoraRank, 0};
            lw.kv_norm       = {rt.kv_norm,    ds41::pack::DTYPE_BF16, ds41::kHeadDim, 0};
            lw.attn_sink     = {st.sink,       ds41::pack::DTYPE_BF16, H_local, 0};
            lw.wq_a = rt.wq_a; lw.wq_b = st.wq_b; lw.wkv = rt.wkv;
            lw.wo_a = st.wo_a; lw.wo_b = rt.wo_b;
            if (ds41::is_kv_source_layer(L)) {
                lw.comp_wkv   = {rt.comp_wkv,   ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
                lw.comp_norm  = {rt.comp_norm,  ds41::pack::DTYPE_BF16, ds41::kHeadDim, 0};
                if (ds41::runtime::compress_ratio_for_layer(L) == 2) {
                    lw.comp_wgate = {rt.comp_wgate, ds41::pack::DTYPE_BF16, ds41::kHeadDim, H};
                }
                lw.idx_wk     = {rt.idx_wk,     ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, ds41::kHeadDim};
                lw.idx_k_norm = {rt.idx_knorm,  ds41::pack::DTYPE_BF16, ds41::kIndexHeadDim, 0};
            }
            if (ds41::runtime::is_index_source_layer(L)) {
                lw.idx_wq_b         = rt.idx_wq_b;
                lw.idx_weights_proj = {rt.idx_wproj, ds41::pack::DTYPE_BF16, ds41::kIndexHeads, H};
            }
            lw.ffn_gate_weight  = {rt.gate_w, ds41::pack::DTYPE_BF16, E, H};
            lw.ffn_gate_bias    = {rt.gate_b, ds41::pack::DTYPE_F32, E, 0};
            lw.shared_w1 = st.shared_w1; lw.shared_w3 = st.shared_w3; lw.shared_w2 = st.shared_w2;
            lw.experts = exp;
            weights_all[r].set_manual_layer(L, lw);
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());
}

// ============================================================================
// Exact 4-Rank In-Process TP4 Communicator WITH True Direct-MR W2 Ring!
// ============================================================================
struct InProcTp4DirectMrComm {
    static constexpr size_t kMaxSlotQBytes = 12u * 1024u * 1024u;
    static constexpr size_t kTxSlotFloats  = 3u * (kMaxSlotQBytes / sizeof(float));

    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    int epoch = 0;

    std::array<std::vector<uint8_t>, 4> bufs;
    std::array<std::vector<float>, 4>   f32_bufs;
    std::array<std::vector<ds41::runtime::DistributedArgmaxCandidate>, 4> arg_bufs;
    prefill_test::HostGather host_gather;

    // Direct-MR TX buffers per rank x slot (exact GpuRingDevState layout!)
    std::array<std::array<float*, ds41::comm::kGpuDirectRingSlots>, 4> d_tx{};
    std::array<ds41::comm::GpuRingDevState*, 4> d_ring_ds{};
    std::array<uint64_t, 4> tx_seq{};
    std::array<std::array<uint64_t, ds41::comm::kGpuDirectRingSlots>, 4> dec_band_seq{};
    std::array<std::vector<uint32_t>, 4> reserved_slots; // FIFO of desc_idx % 4 from reserve_tx -> signal_tx!
    std::array<size_t, 4> reserved_head{};
    // Host staging for canonical 4-rank Direct-MR exchange per slot (4 slots in flight!)
    std::array<std::array<std::vector<float>, 4>, ds41::comm::kGpuDirectRingSlots> h_dmr_tx; // [slot][src_rank] -> 3 * q_elems
    std::array<size_t, ds41::comm::kGpuDirectRingSlots> slot_q_elems{};

    // DS41_PREFILL_AG_DIRECT_MR=1: per-rank gather region in the same kind of memory as the engine's
    // ring slab (CU_MEM_LOCATION_TYPE_HOST_NUMA). The host copies stand in for the NIC.
    std::array<ds41::comm::GpuDirectRingAllocation, 4> ag_region{};
    std::array<uint32_t*, 4> d_ag_fault{};
    std::array<std::array<bool, 4>, 4> ag_sent{}; // [rank][buffer] sent since the last TX credit wait
    uint64_t ag_dmr_calls = 0;

    uint64_t ag_calls = 0, rs_calls = 0, a2a_calls = 0, dmr_calls = 0, dmr_decoupled_calls = 0, ar_calls = 0;

    void init() {
        for (int r = 0; r < 4; ++r) {
            ds41::comm::GpuRingDevState h_ds{};
            h_ds.self_rank = static_cast<uint32_t>(r);
            h_ds.direct_mr_enabled = 1u;
            h_ds.fault_cached = 0u;
            for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) {
                CHECK_CUDA(cudaMalloc(&d_tx[r][s], kTxSlotFloats * sizeof(float)));
                CHECK_CUDA(cudaMemset(d_tx[r][s], 0, kTxSlotFloats * sizeof(float)));
                h_ds.direct_tx_slot[s] = {d_tx[r][s], static_cast<uint32_t>(r), s, 1u, 0u};
            }
            CHECK_CUDA(cudaMalloc(&d_ring_ds[r], sizeof(h_ds)));
            CHECK_CUDA(cudaMemcpy(d_ring_ds[r], &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice));
            if (ds41::prefill_ag_dmr::env_requested()) {
                CHECK_TRUE(ds41::comm::GpuDirectRingAllocator::allocate_raw(
                               ds41::prefill_ag_dmr::kRegionBytes, 0, 0, /*prefer_vmm=*/true,
                               /*allow_cuda_mapped=*/false, /*allow_posix=*/false, ag_region[r]) &&
                               ag_region[r].host_ptr != nullptr && ag_region[r].dev_ptr != nullptr,
                           "HOST_NUMA gather region");
                CHECK_CUDA(cudaMalloc(&d_ag_fault[r], sizeof(uint32_t)));
                CHECK_CUDA(cudaMemset(d_ag_fault[r], 0, sizeof(uint32_t)));
            }
        }
    }

    ~InProcTp4DirectMrComm() {
        for (int r = 0; r < 4; ++r) {
            for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) {
                if (d_tx[r][s]) cudaFree(d_tx[r][s]);
            }
            if (d_ring_ds[r]) cudaFree(d_ring_ds[r]);
            if (d_ag_fault[r]) cudaFree(d_ag_fault[r]);
            ds41::comm::GpuDirectRingAllocator::free_raw(ag_region[r]);
        }
    }

    void reset_counters() {
        ag_dmr_calls = 0;
        ag_calls = rs_calls = a2a_calls = dmr_calls = dmr_decoupled_calls = ar_calls = 0;
        tx_seq.fill(0);
        for (int r = 0; r < 4; ++r) {
            dec_band_seq[r].fill(0);
            reserved_slots[r].clear();
            reserved_head[r] = 0;
        }
    }

    void barrier_run(const std::function<void()>& leader_fn) {
        std::unique_lock<std::mutex> lk(mu);
        const int my_ep = epoch;
        if (++arrived == 4) {
            leader_fn();
            arrived = 0;
            ++epoch;
            cv.notify_all();
        } else {
            cv.wait(lk, [&]() { return epoch != my_ep; });
        }
    }

    ds41::runtime::Tp4CommHooks hooks(int rank) {
        ds41::runtime::Tp4CommHooks h{};
        h.sp_prefill_enabled = true;
        h.sp_w2_overlap_enabled = true;
        h.ring_direct_a2a_active = true;

        h.allreduce_f32 = [this, rank](float* d_buf, size_t n, cudaStream_t s, uint32_t) -> bool {
            CHECK_CUDA(cudaStreamSynchronize(s));
            f32_bufs[rank].resize(n);
            CHECK_CUDA(cudaMemcpy(f32_bufs[rank].data(), d_buf, n * sizeof(float), cudaMemcpyDeviceToHost));
            barrier_run([&]() {
                ++ar_calls;
                for (size_t i = 0; i < n; ++i) {
                    float sum = (f32_bufs[0][i] + f32_bufs[1][i]) + (f32_bufs[2][i] + f32_bufs[3][i]);
                    for (int r = 0; r < 4; ++r) f32_bufs[r][i] = sum;
                }
            });
            CHECK_CUDA(cudaMemcpy(d_buf, f32_bufs[rank].data(), n * sizeof(float), cudaMemcpyHostToDevice));
            return true;
        };
        h.reducescatter_f32_to_bf16 = [this, rank](const float* d_in, uint16_t* d_out, size_t total_elems, cudaStream_t s, uint32_t) -> bool {
            CHECK_CUDA(cudaStreamSynchronize(s));
            const size_t q = total_elems / 4u;
            f32_bufs[rank].resize(total_elems);
            CHECK_CUDA(cudaMemcpy(f32_bufs[rank].data(), d_in, total_elems * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<__nv_bfloat16> q_bf16(q);
            barrier_run([&]() { ++rs_calls; });
            for (size_t i = 0; i < q; ++i) {
                const size_t idx = static_cast<size_t>(rank) * q + i;
                float sum = (f32_bufs[0][idx] + f32_bufs[1][idx]) + (f32_bufs[2][idx] + f32_bufs[3][idx]);
                q_bf16[i] = __float2bfloat16(sum);
            }
            barrier_run([]() {});
            CHECK_CUDA(cudaMemcpy(d_out, q_bf16.data(), q * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            return true;
        };
        h.allgather_bytes = [this, rank](const void* d_in, void* d_out, size_t q_bytes, cudaStream_t s, uint32_t) -> bool {
            CHECK_CUDA(cudaStreamSynchronize(s));
            bufs[rank].resize(q_bytes);
            CHECK_CUDA(cudaMemcpy(bufs[rank].data(), d_in, q_bytes, cudaMemcpyDeviceToHost));
            barrier_run([&]() { ++ag_calls; });
            std::vector<uint8_t> full(4u * q_bytes);
            for (int r = 0; r < 4; ++r) {
                std::memcpy(full.data() + static_cast<size_t>(r) * q_bytes, bufs[r].data(), q_bytes);
            }
            barrier_run([]() {});
            CHECK_CUDA(cudaMemcpy(d_out, full.data(), 4u * q_bytes, cudaMemcpyHostToDevice));
            return true;
        };
        if (ag_region[rank].dev_ptr != nullptr) {
            h.prefill_ag_dmr_region       = static_cast<uint8_t*>(ag_region[rank].dev_ptr);
            h.prefill_ag_dmr_region_bytes = ds41::prefill_ag_dmr::kRegionBytes;
            h.prefill_ag_dmr_fault_flag   = d_ag_fault[rank];
            h.prefill_ag_dmr_wait_tx_credit = [this, rank](cudaStream_t) -> bool {
                ag_sent[rank].fill(false);
                return true;
            };
            h.prefill_ag_dmr_allgather = [this, rank](int buffer, size_t off, size_t q, cudaStream_t s) -> bool {
                CHECK_TRUE(!ag_sent[rank][buffer], "a gather buffer was refilled without a TX credit wait");
                CHECK_TRUE(off + 4u * q <= ds41::prefill_ag_dmr::kRegionBytes, "gather outside the region");
                CHECK_CUDA(cudaStreamSynchronize(s));
                const auto quarter = [&](int at_rank, int of_rank) {
                    return static_cast<uint8_t*>(ag_region[at_rank].host_ptr) + off + static_cast<size_t>(of_rank) * q;
                };
                bufs[rank].assign(quarter(rank, rank), quarter(rank, rank) + q);
                barrier_run([&]() { ++ag_dmr_calls; });
                for (int r = 0; r < 4; ++r) {
                    CHECK_TRUE(bufs[r].size() == q, "ranks disagree on the quarter size");
                    if (r != rank) std::memcpy(quarter(rank, r), bufs[r].data(), q);
                }
                std::atomic_thread_fence(std::memory_order_seq_cst);
                barrier_run([]() {});
                ag_sent[rank][buffer] = true;
                return true;
            };
        }
        h.alltoall_bytes = [this, rank](const void* d_in, void* d_out, size_t q_bytes, cudaStream_t s, uint32_t) -> bool {
            CHECK_CUDA(cudaStreamSynchronize(s));
            bufs[rank].resize(4u * q_bytes);
            CHECK_CUDA(cudaMemcpy(bufs[rank].data(), d_in, 4u * q_bytes, cudaMemcpyDeviceToHost));
            barrier_run([&]() { ++a2a_calls; });
            std::vector<uint8_t> rx(4u * q_bytes);
            for (int src = 0; src < 4; ++src) {
                std::memcpy(rx.data() + static_cast<size_t>(src) * q_bytes,
                            bufs[src].data() + static_cast<size_t>(rank) * q_bytes, q_bytes);
            }
            barrier_run([]() {});
            CHECK_CUDA(cudaMemcpy(d_out, rx.data(), 4u * q_bytes, cudaMemcpyHostToDevice));
            return true;
        };
        h.allreduce_argmax = [this, rank](ds41::runtime::DistributedArgmaxCandidate* c, int M, uint32_t) -> bool {
            arg_bufs[rank].assign(c, c + M);
            barrier_run([&]() {
                for (int m = 0; m < M; ++m) {
                    auto best = arg_bufs[0][m];
                    for (int r = 1; r < 4; ++r) {
                        if (arg_bufs[r][m].score > best.score ||
                            (arg_bufs[r][m].score == best.score && arg_bufs[r][m].token_id < best.token_id)) {
                            best = arg_bufs[r][m];
                        }
                    }
                    for (int r = 0; r < 4; ++r) arg_bufs[r][m] = best;
                }
            });
            for (int m = 0; m < M; ++m) c[m] = arg_bufs[rank][m];
            return true;
        };

        h.allgather_host_small = [this, rank](const void* in, void* out, size_t n, uint32_t seq) {
            return host_gather.gather(rank, in, out, n, seq, [this]() { barrier_run([]() {}); });
        };

        // True 4-Rank Direct-MR W2 Ring Hooks (canonical `((v0 + v1) + (v2 + v3))`!)
        h.w2_direct_mr_enabled = true;
        h.w2_direct_mr_max_q_bytes = kMaxSlotQBytes;
        h.w2_direct_mr_pairwise_min_bytes = ds41::comm::kGpuDirectRingPairwiseMinBytes;
        h.w2_direct_mr_ring_slots = ds41::comm::kGpuDirectRingSlots;
        h.w2_direct_mr_ring_ds = static_cast<void*>(d_ring_ds[rank]);

        h.w2_direct_mr_reserve_tx = [this, rank](
            uint32_t desc_idx, size_t q_elems, size_t pad_zero_start, size_t pad_zero_count,
            float* d_local_q_f32, cudaStream_t s, uint32_t pad_rank_mask
        ) -> bool {
            const uint32_t slot = desc_idx % ds41::comm::kGpuDirectRingSlots;
            reserved_slots[rank].push_back(slot);
            if (pad_zero_count > 0u) {
                for (int p = 0; p < 3; ++p) {
                    const int dst_r = ds41::comm::ring_peer_rank(rank, p);
                    if (pad_rank_mask & (1u << dst_r)) {
                        CHECK_CUDA(cudaMemsetAsync(
                            d_tx[rank][slot] + static_cast<size_t>(p) * q_elems + pad_zero_start,
                            0, pad_zero_count * sizeof(float), s));
                    }
                }
                if (d_local_q_f32 && (pad_rank_mask & (1u << rank))) {
                    CHECK_CUDA(cudaMemsetAsync(
                        d_local_q_f32 + pad_zero_start, 0, pad_zero_count * sizeof(float), s));
                }
            }
            return true;
        };

        h.w2_direct_mr_signal_tx = [this, rank](size_t q_elems, cudaStream_t s, uint32_t) -> bool {
            CHECK_CUDA(cudaStreamSynchronize(s));
            const uint64_t seq = tx_seq[rank]++;
            const uint32_t seq_slot = static_cast<uint32_t>(seq % ds41::comm::kGpuDirectRingSlots);
            const uint32_t dev_slot = reserved_slots[rank][reserved_head[rank]++];
            h_dmr_tx[seq_slot][rank].resize(3u * q_elems);
            CHECK_CUDA(cudaMemcpy(h_dmr_tx[seq_slot][rank].data(), d_tx[rank][dev_slot],
                                  3u * q_elems * sizeof(float), cudaMemcpyDeviceToHost));
            barrier_run([&]() {
                ++dmr_calls;
                slot_q_elems[seq_slot] = q_elems;
            });
            return true;
        };

        h.w2_direct_mr_wait_reduce = [this, rank](
            const float* d_local_q_f32, uint16_t* d_out_bf16, uint16_t* d_out_bf16_b,
            size_t q_elems, int dst_row_stride, int band_cols, int band_col_base,
            int split_ma_sp, cudaStream_t s, uint64_t seq_lag
        ) -> bool {
            CHECK_CUDA(cudaStreamSynchronize(s));
            const uint64_t target_seq = tx_seq[rank] - 1ull - seq_lag;
            const uint32_t slot = static_cast<uint32_t>(target_seq % ds41::comm::kGpuDirectRingSlots);
            std::vector<float> h_loc(q_elems);
            CHECK_CUDA(cudaMemcpy(h_loc.data(), d_local_q_f32, q_elems * sizeof(float), cudaMemcpyDeviceToHost));

            // Canonical 4-rank tree sum: ((v0 + v1) + (v2 + v3)) -> BF16
            // Direct-MR packs the three remote quarters in XOR peer order.
            const int q_rows = static_cast<int>(q_elems / static_cast<size_t>(band_cols));
            std::vector<__nv_bfloat16> out_band(q_elems);
            for (size_t i = 0; i < q_elems; ++i) {
                float v[4];
                for (int src = 0; src < 4; ++src) {
                    if (src == rank) {
                        v[src] = h_loc[i];
                    } else {
                        const int pk = ds41::comm::ring_peer_index(src, rank);
                        v[src] = h_dmr_tx[slot][src][static_cast<size_t>(pk) * q_elems + i];
                    }
                }
                const float sum = (v[0] + v[1]) + (v[2] + v[3]);
                out_band[i] = __float2bfloat16(sum);
            }
            barrier_run([]() {});

            // Scatter strided band into d_out_bf16 (and optional d_out_bf16_b)
            for (int row = 0; row < q_rows; ++row) {
                uint16_t* dst_row = nullptr;
                if (split_ma_sp > 0 && row >= split_ma_sp && d_out_bf16_b != nullptr) {
                    dst_row = d_out_bf16_b + static_cast<size_t>(row - split_ma_sp) * dst_row_stride + band_col_base;
                } else {
                    dst_row = d_out_bf16 + static_cast<size_t>(row) * dst_row_stride + band_col_base;
                }
                CHECK_CUDA(cudaMemcpyAsync(
                    dst_row, out_band.data() + static_cast<size_t>(row) * band_cols,
                    static_cast<size_t>(band_cols) * sizeof(__nv_bfloat16),
                    cudaMemcpyHostToDevice, s));
            }
            CHECK_CUDA(cudaStreamSynchronize(s));
            return true;
        };

        h.w2_direct_mr_signal_tx_decoupled = [this, rank](
            size_t q_elems, cudaStream_t s, uint32_t, uint32_t band_slot
        ) -> bool {
            CHECK_CUDA(cudaStreamSynchronize(s));
            const uint64_t seq = tx_seq[rank]++;
            const uint32_t seq_slot = static_cast<uint32_t>(seq % ds41::comm::kGpuDirectRingSlots);
            const uint32_t dev_slot = reserved_slots[rank][reserved_head[rank]++];
            dec_band_seq[rank][band_slot % ds41::comm::kGpuDirectRingSlots] = seq;
            h_dmr_tx[seq_slot][rank].resize(3u * q_elems);
            CHECK_CUDA(cudaMemcpy(h_dmr_tx[seq_slot][rank].data(), d_tx[rank][dev_slot],
                                  3u * q_elems * sizeof(float), cudaMemcpyDeviceToHost));
            barrier_run([&]() {
                ++dmr_calls;
                ++dmr_decoupled_calls;
                slot_q_elems[seq_slot] = q_elems;
            });
            return true;
        };

        h.w2_direct_mr_wait_reduce_band = [this, rank](
            const float* d_local_q_f32, uint16_t* d_out_bf16, uint16_t* d_out_bf16_b,
            size_t q_elems, int dst_row_stride, int band_cols, int band_col_base,
            int split_ma_sp, cudaStream_t s, uint32_t band_slot
        ) -> bool {
            CHECK_CUDA(cudaStreamSynchronize(s));
            const uint64_t target_seq = dec_band_seq[rank][band_slot % ds41::comm::kGpuDirectRingSlots];
            const uint32_t slot = static_cast<uint32_t>(target_seq % ds41::comm::kGpuDirectRingSlots);
            std::vector<float> h_loc(q_elems);
            CHECK_CUDA(cudaMemcpy(h_loc.data(), d_local_q_f32, q_elems * sizeof(float), cudaMemcpyDeviceToHost));

            const int q_rows = static_cast<int>(q_elems / static_cast<size_t>(band_cols));
            std::vector<__nv_bfloat16> out_band(q_elems);
            for (size_t i = 0; i < q_elems; ++i) {
                float v[4];
                for (int src = 0; src < 4; ++src) {
                    if (src == rank) {
                        v[src] = h_loc[i];
                    } else {
                        const int pk = ds41::comm::ring_peer_index(src, rank);
                        v[src] = h_dmr_tx[slot][src][static_cast<size_t>(pk) * q_elems + i];
                    }
                }
                const float sum = (v[0] + v[1]) + (v[2] + v[3]);
                out_band[i] = __float2bfloat16(sum);
            }
            barrier_run([]() {});

            for (int row = 0; row < q_rows; ++row) {
                uint16_t* dst_row = nullptr;
                if (split_ma_sp > 0 && row >= split_ma_sp && d_out_bf16_b != nullptr) {
                    dst_row = d_out_bf16_b + static_cast<size_t>(row - split_ma_sp) * dst_row_stride + band_col_base;
                } else {
                    dst_row = d_out_bf16 + static_cast<size_t>(row) * dst_row_stride + band_col_base;
                }
                CHECK_CUDA(cudaMemcpyAsync(
                    dst_row, out_band.data() + static_cast<size_t>(row) * band_cols,
                    static_cast<size_t>(band_cols) * sizeof(__nv_bfloat16),
                    cudaMemcpyHostToDevice, s));
            }
            CHECK_CUDA(cudaStreamSynchronize(s));
            return true;
        };
        return h;
    }
};

struct WorkerResult {
    int32_t tok = -1;
    uint64_t ag = 0, rs = 0, a2a = 0, dmr = 0, ar = 0;
    std::vector<float> logits_4ranks; // 4 * V_local floats
};

void run_worker(const char* tag, const char* dump_path, int M, int start_layer, int end_layer, int binv) {
    setenv("DS41_CED_PREFILL", "1", 1);
    setenv("DS41_CED_EXACT_TRIM", "1", 1);
    setenv("DS41_SP_PREFILL", "1", 1);
    setenv("DS41_CED_CYCLIC4_SP", "1", 1);
    setenv("DS41_INLINE_WIN_PREV", "1", 1);
    setenv("DS41_BATCH_INVARIANT_EXACT", binv ? "1" : "0", 1);
    setenv("DS41_PREFILL_PINGPONG", "0", 1); // Force Mode 0 for L0..L19 PF_4K verification
    // Single-process 4-thread harness: disable process-global cublasLt workspace so 4 threads don't race on it!
    setenv("DS41_PREFILL_CUBLASLT", "0", 1);

    Arena arena;
    std::array<ds41::runtime::Ds41ModelWeights, 4> ws;
    build_sharded_tp4_models(arena, ws);

    InProcTp4DirectMrComm comm;
    comm.init();

    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.kv_pool_tokens = 8192;
    cfg.max_batch_tokens = std::max(4096, ((M + 127) / 128) * 128);
    cfg.start_layer = start_layer;
    cfg.end_layer   = end_layer;
    cfg.run_embed   = true;
    cfg.run_lm_head = true;

    std::array<ds41::runtime::Ds41Tp4Runtime, 4> rts;
    for (int r = 0; r < 4; ++r) {
        std::string err;
        CHECK_TRUE(rts[r].init(&ws[r], cfg, comm.hooks(r), {}, &err), err.c_str());
        // Deterministically initialize kv_pool_ pages so standalone L20..L39 runs never read stale VRAM!
        auto& kvp = rts[r].kv_pool();
        const size_t tp = static_cast<size_t>(kvp.total_pages());
        if (kvp.d_comp_kv_pool())     CHECK_CUDA(cudaMemset(kvp.d_comp_kv_pool(), 0, tp * 64u * 512u * 2u));
        if (kvp.d_comp_kv_fp4_pool()) CHECK_CUDA(cudaMemset(kvp.d_comp_kv_fp4_pool(), 0, tp * 64u * 288u));
        if (kvp.d_idx_k_pool())       CHECK_CUDA(cudaMemset(kvp.d_idx_k_pool(), 0, tp * 64u * 128u * 2u));
        if (kvp.d_idx_k_packed_pool())CHECK_CUDA(cudaMemset(kvp.d_idx_k_packed_pool(), 0, tp * 64u * 68u));
        if (kvp.d_win_ring())         CHECK_CUDA(cudaMemset(kvp.d_win_ring(), 0, static_cast<size_t>(cfg.max_slots) * kvp.num_layers() * 128u * 512u * 2u));
    }

    std::vector<int32_t> s(M, 0), toks(M), pos(M);
    for (int i = 0; i < M; ++i) {
        toks[i] = (i * 29 + 11) % 1024;
        pos[i]  = i;
    }
    const int V_local = ws[0].head_weight().rows;

    // Run 1 warmup pass (also executes lazy DEC_CQSP64 sharded gather once cleanly) then 1 measured pass!
    WorkerResult res{};
    res.logits_4ranks.resize(static_cast<size_t>(4) * V_local);
    for (int pass = 0; pass < 2; ++pass) {
        comm.reset_counters();
        std::array<std::thread, 4> th;
        for (int r = 0; r < 4; ++r) {
            th[r] = std::thread([&, r]() {
                CHECK_TRUE(rts[r].kv_pool().reset_slot(0), "reset_slot");
                ds41::runtime::ForwardOutput fo{};
                fo.lm_head_last_row_only = true;
                fo.h_local_logits_out  = res.logits_4ranks.data() + static_cast<size_t>(r) * V_local;
                fo.h_local_logits_rows = 1;
                std::string err;
                CHECK_TRUE(rts[r].forward_tokens(
                    s.data(), toks.data(), pos.data(), M, nullptr, &fo, nullptr, nullptr, &err,
                    static_cast<uint32_t>(M)), err.c_str());
                if (r == 0) res.tok = fo.sampled[M - 1].token_id;
            });
        }
        for (auto& t : th) t.join();
    }
    res.ag = comm.ag_calls; res.rs = comm.rs_calls; res.a2a = comm.a2a_calls;
    res.dmr = comm.dmr_calls; res.ar = comm.ar_calls;

    std::printf("  [%s] M=%d L=%d..%d BINV=%d | tok=%d | AG=%llu A2A=%llu RS=%llu DMR=%llu AR=%llu (tot=%llu)\n",
                tag, M, start_layer, end_layer - 1, binv, res.tok,
                static_cast<unsigned long long>(res.ag),
                static_cast<unsigned long long>(res.a2a),
                static_cast<unsigned long long>(res.rs),
                static_cast<unsigned long long>(res.dmr),
                static_cast<unsigned long long>(res.ar),
                static_cast<unsigned long long>(res.ag + res.a2a + res.rs + res.dmr + res.ar));

    std::ofstream out(dump_path, std::ios::binary);
    CHECK_TRUE(out.good(), "open dump_path for write");
    out.write(reinterpret_cast<const char*>(&res.tok), sizeof(res.tok));
    out.write(reinterpret_cast<const char*>(&res.ag), sizeof(res.ag));
    out.write(reinterpret_cast<const char*>(&res.a2a), sizeof(res.a2a));
    out.write(reinterpret_cast<const char*>(&res.rs), sizeof(res.rs));
    out.write(reinterpret_cast<const char*>(&res.dmr), sizeof(res.dmr));
    out.write(reinterpret_cast<const char*>(&res.ar), sizeof(res.ar));
    uint64_t n_floats = res.logits_4ranks.size();
    out.write(reinterpret_cast<const char*>(&n_floats), sizeof(n_floats));
    out.write(reinterpret_cast<const char*>(res.logits_4ranks.data()), n_floats * sizeof(float));
    CHECK_TRUE(out.good(), "write dump_path");
}

WorkerResult load_result(const char* path) {
    std::ifstream in(path, std::ios::binary);
    CHECK_TRUE(in.good(), "open dump_path for read");
    WorkerResult res{};
    in.read(reinterpret_cast<char*>(&res.tok), sizeof(res.tok));
    in.read(reinterpret_cast<char*>(&res.ag), sizeof(res.ag));
    in.read(reinterpret_cast<char*>(&res.a2a), sizeof(res.a2a));
    in.read(reinterpret_cast<char*>(&res.rs), sizeof(res.rs));
    in.read(reinterpret_cast<char*>(&res.dmr), sizeof(res.dmr));
    in.read(reinterpret_cast<char*>(&res.ar), sizeof(res.ar));
    uint64_t n_floats = 0;
    in.read(reinterpret_cast<char*>(&n_floats), sizeof(n_floats));
    res.logits_4ranks.resize(n_floats);
    in.read(reinterpret_cast<char*>(res.logits_4ranks.data()), n_floats * sizeof(float));
    CHECK_TRUE(in.good(), "read dump_path");
    return res;
}

void spawn_worker(
    const char* self_exe, const char* tag, const char* dump_path,
    int M, int start_layer, int end_layer, int binv,
    int dec_cqsp64, int mhc_p21b, int ced_w2_p24b, int dmr_bands_override
) {
    pid_t pid = fork();
    CHECK_TRUE(pid >= 0, "fork failed");
    if (pid == 0) {
        setenv("DS41_DEC_CQSP64", dec_cqsp64 ? "1" : "0", 1);
        setenv("DS41_PREFILL_MHC_P21B", mhc_p21b ? "1" : "0", 1);
        setenv("DS41_CED_W2_P24B", ced_w2_p24b ? "1" : "0", 1);
        if (dmr_bands_override > 0) {
            setenv("DS41_W2_DIRECT_MR_BANDS", std::to_string(dmr_bands_override).c_str(), 1);
        } else {
            unsetenv("DS41_W2_DIRECT_MR_BANDS");
        }
        std::string s_m = std::to_string(M);
        std::string s_sl = std::to_string(start_layer);
        std::string s_el = std::to_string(end_layer);
        std::string s_bi = std::to_string(binv);
        execl(self_exe, self_exe, "--worker", tag, dump_path, s_m.c_str(), s_sl.c_str(), s_el.c_str(), s_bi.c_str(), nullptr);
        std::perror("execl");
        _exit(127);
    }
    int status = 0;
    CHECK_TRUE(waitpid(pid, &status, 0) == pid, "waitpid failed");
    CHECK_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0, "worker exited non-zero!");
}

void compare_results(const char* suite_name, const WorkerResult& base, const WorkerResult& cand) {
    CHECK_TRUE(base.logits_4ranks.size() == cand.logits_4ranks.size(), "logit vector size mismatch");
    size_t diffs = 0;
    for (size_t i = 0; i < base.logits_4ranks.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &base.logits_4ranks[i], 4);
        std::memcpy(&b, &cand.logits_4ranks[i], 4);
        if (a != b) ++diffs;
    }
    std::printf("  => [%s] 4-rank logit bit diffs = %zu / %zu | tok: %d vs %d\n",
                suite_name, diffs, base.logits_4ranks.size(), base.tok, cand.tok);
    CHECK_TRUE(diffs == 0 && base.tok == cand.tok, "0-ULP BIT-EXACT PARITY FAILED!");
}

// Coupled reserved-signal GPU regression: inject a sticky ctrl->fault AFTER
// ds41_ring_reserve_tx_slot_kernel succeeds and BEFORE coupled
// ds41_ring_signal_ready_kernel(..., reserved_desc=0) executes.
// Verify sticky fault suppresses doorbell publication and leaves gpu_seq_counter unchanged!
void test_coupled_signal_sticky_fault_gpu() {
    ds41::comm::GpuDirectRingControl* ctrl_h = nullptr;
    ds41::comm::GpuDirectRingControl* ctrl_d = nullptr;
    CHECK_CUDA(cudaHostAlloc(&ctrl_h, sizeof(*ctrl_h), cudaHostAllocMapped));
    CHECK_CUDA(cudaHostGetDevicePointer(&ctrl_d, ctrl_h, 0));
    std::memset(ctrl_h, 0, sizeof(*ctrl_h));
    ctrl_h->direct_mr_enabled = 1u;

    uint8_t* tx_d = nullptr;
    CHECK_CUDA(cudaMalloc(&tx_d, 4096));
    ds41::comm::GpuRingDevState ds_h{};
    ds_h.self_rank = 0u;
    ds_h.direct_mr_enabled = 1u;
    for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) {
        ds_h.tx_buf[s] = tx_d;
    }
    ds41::comm::GpuRingDevState* ds_d = nullptr;
    CHECK_CUDA(cudaMalloc(&ds_d, sizeof(*ds_d)));
    CHECK_CUDA(cudaMemcpy(ds_d, &ds_h, sizeof(ds_h), cudaMemcpyHostToDevice));

    ds41::comm::ds41_ring_reserve_tx_slot_kernel<<<1, 32>>>(
        ctrl_d, ds_d, 0u, 64ull, 0ull, 0ull, nullptr, 10000u, 0u, 1ull);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(&ds_h, ds_d, sizeof(ds_h), cudaMemcpyDeviceToHost));
    CHECK_TRUE(ds_h.direct_tx_slot[0].ok == 1u && ds_h.direct_tx_slot[0].target_seq == 1ull,
               "expected initial TX slot reservation to succeed");
    CHECK_TRUE(ds_h.fault_cached == 0u, "expected fault_cached == 0 after clean reservation");

    // Asynchronous transport fault raised between TX reservation and coupled signal.
    __atomic_or_fetch(&ctrl_h->fault, ds41::comm::kRingStatusTransportFailed, __ATOMIC_RELEASE);

    ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1>>>(
        ctrl_d, ds41::comm::GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
        64ull, static_cast<uint32_t>(sizeof(float)), 0u, ds_d, /*reserved_desc=*/0);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(&ds_h, ds_d, sizeof(ds_h), cudaMemcpyDeviceToHost));
    CHECK_TRUE(ds_h.fault_cached == 1u, "coupled reserved signal must latch fault_cached=1 on sticky ctrl->fault");
    CHECK_TRUE(ds_h.gpu_seq_counter == 0ull, "coupled reserved signal must NOT advance ds->gpu_seq_counter on fault");
    CHECK_TRUE(ctrl_h->gpu_seq_counter == 0ull, "coupled reserved signal must NOT advance ctrl->gpu_seq_counter on fault");
    for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) {
        CHECK_TRUE(ctrl_h->slots[s].gpu_ready_seq == 0ull, "coupled reserved signal must NOT publish doorbell on fault");
    }
    CHECK_TRUE(ctrl_h->fault == ds41::comm::kRingStatusTransportFailed, "sticky fault code must be preserved");

    CHECK_CUDA(cudaFree(ds_d));
    CHECK_CUDA(cudaFree(tx_d));
    CHECK_CUDA(cudaFreeHost(ctrl_h));
    std::printf("[PASS] test_coupled_signal_sticky_fault_gpu (reserved coupled signal suppressed on sticky fault)\n");
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc >= 8 && std::strcmp(argv[1], "--worker") == 0) {
        run_worker(argv[2], argv[3], std::atoi(argv[4]), std::atoi(argv[5]), std::atoi(argv[6]), std::atoi(argv[7]));
        return 0;
    }

    if (argc == 2 && std::strcmp(argv[1], "--p42d") == 0) {
        test_coupled_signal_sticky_fault_gpu();
        // Fresh workers ensure cached env switches and graph state are independent.
        const std::string path = "/tmp/ds41_p42d_" + std::to_string(getpid()) + ".bin";
        auto run = [&](bool candidate) {
            setenv("DS41_CED_P42D_FUSE_SHARED", candidate ? "1" : "0", 1);
            setenv("DS41_CED_P42D_PERSIST_M32", candidate ? "1" : "0", 1);
            setenv("DS41_CED_W2_P24B_MIN_M", candidate ? "320" : "577", 1);
            setenv("DS41_PREFILL_INBAND_SHARED_W2", "1", 1);
            spawn_worker(argv[0], candidate ? "P42D" : "P24B", path.c_str(),
                         4096, 20, 40, 1, 1, 1, 1, 5);
            auto result = load_result(path.c_str());
            std::remove(path.c_str());
            return result;
        };
        const auto base = run(false);
        const auto candidate = run(true);
        CHECK_TRUE(base.dmr == 75 && candidate.dmr == 85 && base.rs == candidate.rs + 2,
                   "expected L35 and L36 to switch from P13C to five Direct-MR bands each");
        CHECK_TRUE(base.logits_4ranks.size() == ds41::kVocabSize, "missing logits");
        compare_results("P42D CED L20..39 BINV=1", base, candidate);
        return 0;
    }

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Pass 24B 4-Rank TP4 Sharded + Direct-MR 0-ULP End-to-End GPU Parity ===\n");
    std::printf("Device: %s (sm_%d%d, %d SMs)\n\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    const char* f_base = "/tmp/ds41_p24b_base.bin";
    const char* f_cand = "/tmp/ds41_p24b_cand.bin";

    // Suite A: Full 20-layer CED L20..L39 (M=4096, BINV=0, sharded attention + Direct-MR W2!)
    // Suite A specifically checks the P24B threshold regime (MIN_M=577 -> L35..L36 stay P13C);
    // `--p42d` checks the shipped P42D threshold (MIN_M=320 -> L35..L36 switch to Direct-MR).
    std::printf("[Suite A] 4-Rank TP4 CED L20..L39 (M=4096, BINV=0, sharded attn + Direct-MR W2)\n");
    setenv("DS41_CED_W2_P24B_MIN_M", "577", 1);
    spawn_worker(argv[0], "BASE", f_base, 4096, 20, 40, 0, /*dec_cq=*/0, /*mhc21b=*/0, /*w2_24b=*/0, 0);
    spawn_worker(argv[0], "P24B", f_cand, 4096, 20, 40, 0, /*dec_cq=*/1, /*mhc21b=*/1, /*w2_24b=*/1, 0);
    unsetenv("DS41_CED_W2_P24B_MIN_M");
    {
        auto b = load_result(f_base);
        auto c = load_result(f_cand);
        compare_results("Suite A: CED L20..L39 M=4096", b, c);
        CHECK_TRUE(b.a2a == 18 && c.a2a == 1, "DEC_CQSP64 must delete all 17 wo_a2a collectives (18 -> 1)");
        CHECK_TRUE(b.ag - c.ag == 4, "DEC_CQSP64 must delete 4 idx_ag collectives (L20/24/28/32)");
        CHECK_TRUE(b.rs == 2 && c.rs == 2 && b.dmr == 75 && c.dmr == 75, "L20..L34 stay 75 DMR bands and L35..L36 stay p13c 0-ULP exact");
    }

    // Suite B1: Odd-M PF_4K Encoder L0..L19 (M=4103, M%4=3, BINV=1):
    //   Mode-0 Pass 21B mHC + TMA wo_b async-proxy fix on non-128-aligned M_sp=1026!
    std::printf("\n[Suite B1] 4-Rank TP4 Odd-M PF_4K Encoder L0..L19 (M=4103, BINV=1, Mode-0 P21B mHC + TMA wo_b)\n");
    spawn_worker(argv[0], "BASE", f_base, 4103, 0, 20, 1, /*dec_cq=*/0, /*mhc21b=*/0, /*w2_24b=*/0, /*dmr_bands=*/0);
    spawn_worker(argv[0], "P24B", f_cand, 4103, 0, 20, 1, /*dec_cq=*/1, /*mhc21b=*/1, /*w2_24b=*/1, /*dmr_bands=*/0);
    {
        auto b = load_result(f_base);
        auto c = load_result(f_cand);
        compare_results("Suite B1: PF_4K Encoder L0..L19 M=4103 BINV=1", b, c);
        CHECK_TRUE(b.dmr == 100 && c.dmr == 100, "M=4103 (<=4608, Pass 29) uses 5-band Direct-MR (100 bands on L0..L19)!");
    }

    // Suite B2: Full 40-layer Odd-M PF_4K L0..L39 (M=4103, M%4=3, BINV=1, ALL 4 PILLARS TOGETHER!):
    //   L0..L19 populates REAL compressed KV + idx_k pools for L20..L39;
    //   L20..L39 exercises Pillar 1 (DEC_CQSP64) + Pillar 2 (P21B mHC) + Pillar 3 (P24B W2) with odd delta_sp_r & pad_rank_mask!
    std::printf("\n[Suite B2] 4-Rank TP4 FULL 40-Layer Odd-M PF_4K L0..L39 (M=4103, BINV=1, ALL 4 PILLARS)\n");
    spawn_worker(argv[0], "BASE", f_base, 4103, 0, 40, 1, /*dec_cq=*/0, /*mhc21b=*/0, /*w2_24b=*/0, /*dmr_bands=*/0);
    spawn_worker(argv[0], "P24B", f_cand, 4103, 0, 40, 1, /*dec_cq=*/1, /*mhc21b=*/1, /*w2_24b=*/1, /*dmr_bands=*/0);
    {
        auto b = load_result(f_base);
        auto c = load_result(f_cand);
        compare_results("Suite B2: FULL 40L PF_4K M=4103 BINV=1", b, c);
        CHECK_TRUE(b.a2a - c.a2a == 17, "DEC_CQSP64 must delete all 17 wo_a2a collectives on full 40L M=4103");
        CHECK_TRUE(b.ag - c.ag == 4, "DEC_CQSP64 must delete 4 idx_ag collectives on full 40L M=4103");
    }

    std::remove(f_base);
    std::remove(f_cand);
    std::printf("\n=== ALL PASS 24B 4-RANK TP4 GPU 0-ULP PARITY SUITES PASSED (0 BIT DIFFS!) ===\n");
    return 0;
}
