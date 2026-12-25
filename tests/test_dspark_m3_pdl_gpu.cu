// tests/test_dspark_m3_pdl_gpu.cu — CUDA differential parity, CUDA Graph capture/replay,
//   and deterministic Direct-MR 1-Wave protocol test for DSpark M3 Dual-PDL MoE (`DS41_DSPARK_MOE_M3_PDL=1`).
//
// Verifies on real sm_121a silicon:
//   1. Exact 0-bit-diff parity (0-ULP) between stock `dspark_moe` and M3 Dual-PDL
//      across BOTH all intermediate buffers (full router_raw, router_eids, router_rw,
//      full active_exp[0..E-1], full expert_offs[0..E], expert_rows, pair_rw, tok_to_pairs,
//      pair_slot, sh_act_fp8, sh_act_sc, r_act_fp8, r_act_sc) AND final FP32 output using
//      completely isolated scratch sets poisoned with DISTINCT patterns (ref=0x5A vs m3=0xA5):
//      - M = 1..8, E_mtp in {8, 24, 40, 120, 128}, both F32 and BF16 gate bias,
//      - M=8 heavy-collision (all 8 tokens sharing the same 3 experts),
//      - Isolated NaN repair, isolated +Inf/-Inf scores, and isolated 6-way finite ties
//        (with direct assertions on raw-score classifications and expected routing IDs),
//      - Deliberately unaligned routed S1/S3/S2 scale pointers (+1/+2/+3 byte offsets).
//   2. CUDA Graph capture & multi-step replay with FIXED gate weights and changing d_x_bf16
//      inputs driving alternating low (n_active == 3) and high (n_active == 24) active-expert
//      counts inside one captured graph, stream-ordered poisoning of ALL M3 intermediates before
//      every replay, direct n_active assertions, and untouched stock ticket sentinel.
//   3. Deterministic Direct-MR 1-Wave protocol (with test-only DS41_RING_TEST_POLL_HOOK
//      handshake + 2s watchdog):
//      - 5-step slot rotation (seq=1..5 crossing kGpuDirectRingSlots=3); for steps 4 & 5,
//        host waits for GPU poll-entry ack, verifies TX canary & unchanged doorbell WHILE
//        credit is withheld, then releases send_done_seq,
//      - Failed credit mid-poll (host waits for poll-entry ack, verifies TX canary, raises
//        ctrl->fault, verifies TX canary still intact, fault_cached==1, seq unchanged, cta_done==0),
//      - Pre-granted credit with live ctrl->fault caught by last-CTA ds41_ring_signal_ready_device
//        (with pre-launch M3 scratch poisoning),
//      - UINT64_MAX -> 0 sequence rollover across 5 steps verifying wrap-aware CAS credit election.

#ifndef DS41_RING_TEST_POLL_HOOK
#define DS41_RING_TEST_POLL_HOOK 1
#endif

#include "ds41_dspark_body_opt.cuh"
#include "ds41_dspark_moe_m3_pdl.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#ifndef DS41_TEST_INTER
#define DS41_TEST_INTER 576
#endif

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

namespace {

constexpr int kH      = 5120;
constexpr int kI      = DS41_TEST_INTER; // expert width per rank: 576 on four ranks, 768 on three, 2304 on one
constexpr int kMaxE   = 128;
constexpr int kMaxM   = 16;
constexpr int kTopK   = 3;
constexpr int kKBlkH  = kH / 32;  // 160
constexpr int kKBlkI  = kI / 32;

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__nv_bfloat16 float_to_bf16(float x) {
    return __float2bfloat16(x);
}

struct ScratchSet {
    float*    d_router_raw  = nullptr;
    int32_t*  d_router_eids = nullptr;
    float*    d_router_rw   = nullptr;
    int32_t*  d_act_exp     = nullptr;
    int32_t*  d_exp_off     = nullptr;
    int32_t*  d_exp_rows    = nullptr;
    float*    d_pair_rw     = nullptr;
    int32_t*  d_tok_pairs   = nullptr;
    uint8_t*  d_pair_slot   = nullptr;
    int32_t*  d_nact        = nullptr;
    uint32_t* d_work_ctr    = nullptr;
    uint8_t*  d_sh_act      = nullptr;
    uint8_t*  d_sh_sc       = nullptr;
    uint8_t*  d_r_act       = nullptr;
    uint8_t*  d_r_sc        = nullptr;
    float*    d_out         = nullptr;

    void alloc() {
        CUDA_CHECK(cudaMalloc(&d_router_raw, static_cast<size_t>(kMaxM) * kMaxE * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_router_eids, static_cast<size_t>(kMaxM * kTopK) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_router_rw, static_cast<size_t>(kMaxM * kTopK) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_act_exp, static_cast<size_t>(kMaxE) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_exp_off, static_cast<size_t>(kMaxE + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_exp_rows, static_cast<size_t>(kMaxM * kTopK) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pair_rw, static_cast<size_t>(kMaxM * kTopK) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tok_pairs, static_cast<size_t>(kMaxM * kTopK) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pair_slot, static_cast<size_t>(kMaxM * kTopK)));
        CUDA_CHECK(cudaMalloc(&d_nact, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_work_ctr, 2u * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_sh_act, static_cast<size_t>(kMaxM) * kI));
        CUDA_CHECK(cudaMalloc(&d_sh_sc, static_cast<size_t>(kMaxM) * kKBlkI));
        CUDA_CHECK(cudaMalloc(&d_r_act, static_cast<size_t>(kMaxM * kTopK) * kI));
        CUDA_CHECK(cudaMalloc(&d_r_sc, static_cast<size_t>(kMaxM * kTopK) * kKBlkI));
        CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(kMaxM) * kH * sizeof(float)));
    }

    void free_all() {
        cudaFree(d_router_raw);
        cudaFree(d_router_eids);
        cudaFree(d_router_rw);
        cudaFree(d_act_exp);
        cudaFree(d_exp_off);
        cudaFree(d_exp_rows);
        cudaFree(d_pair_rw);
        cudaFree(d_tok_pairs);
        cudaFree(d_pair_slot);
        cudaFree(d_nact);
        cudaFree(d_work_ctr);
        cudaFree(d_sh_act);
        cudaFree(d_sh_sc);
        cudaFree(d_r_act);
        cudaFree(d_r_sc);
        cudaFree(d_out);
    }

    // Stream-ordered poisoning of ALL mutable intermediates with caller-chosen distinct byte.
    void poison_async(cudaStream_t stream, int pbyte) const {
        CUDA_CHECK(cudaMemsetAsync(d_router_raw,  pbyte, static_cast<size_t>(kMaxM) * kMaxE * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_router_eids, pbyte, static_cast<size_t>(kMaxM * kTopK) * sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_router_rw,   pbyte, static_cast<size_t>(kMaxM * kTopK) * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_act_exp,     pbyte, static_cast<size_t>(kMaxE) * sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_exp_off,     pbyte, static_cast<size_t>(kMaxE + 1) * sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_exp_rows,    pbyte, static_cast<size_t>(kMaxM * kTopK) * sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_pair_rw,     pbyte, static_cast<size_t>(kMaxM * kTopK) * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_tok_pairs,   pbyte, static_cast<size_t>(kMaxM * kTopK) * sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_pair_slot,   pbyte, static_cast<size_t>(kMaxM * kTopK), stream));
        CUDA_CHECK(cudaMemsetAsync(d_nact,        pbyte, sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_work_ctr,    pbyte, 2u * sizeof(uint32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_sh_act,      pbyte, static_cast<size_t>(kMaxM) * kI, stream));
        CUDA_CHECK(cudaMemsetAsync(d_sh_sc,       pbyte, static_cast<size_t>(kMaxM) * kKBlkI, stream));
        CUDA_CHECK(cudaMemsetAsync(d_r_act,       pbyte, static_cast<size_t>(kMaxM * kTopK) * kI, stream));
        CUDA_CHECK(cudaMemsetAsync(d_r_sc,        pbyte, static_cast<size_t>(kMaxM * kTopK) * kKBlkI, stream));
        CUDA_CHECK(cudaMemsetAsync(d_out,         pbyte, static_cast<size_t>(kMaxM) * kH * sizeof(float), stream));
    }
};

struct M3GpuFixture {
    int sm_count = 48;
    cudaStream_t stream = nullptr;
    cudaStream_t s_aux  = nullptr;
    cudaEvent_t  ev_sh  = nullptr;
    cudaEvent_t  ev_in  = nullptr;

    // Pinned host staging buffers for race-free async uploads on `stream`.
    __nv_bfloat16* h_x_bf16      = nullptr;
    uint8_t*       h_x_fp8       = nullptr;
    uint8_t*       h_x_sc        = nullptr;
    __nv_bfloat16* h_gate_w      = nullptr;
    float*         h_gate_b_f32  = nullptr;
    __nv_bfloat16* h_gate_b_bf16 = nullptr;

    // Device inputs
    __nv_bfloat16* d_x_bf16      = nullptr;
    uint8_t*       d_x_fp8       = nullptr;
    uint8_t*       d_x_sc        = nullptr;
    __nv_bfloat16* d_gate_w      = nullptr;
    float*         d_gate_b_f32  = nullptr;
    __nv_bfloat16* d_gate_b_bf16 = nullptr;

    // Shared weights
    uint8_t* d_sh_w1 = nullptr; uint8_t* d_sh_s1 = nullptr;
    uint8_t* d_sh_w3 = nullptr; uint8_t* d_sh_s3 = nullptr;
    uint8_t* d_sh_w2 = nullptr; uint8_t* d_sh_s2 = nullptr;

    // Routed weights (aligned slabs) + intentionally unaligned raw scale slabs (+1/+2/+3 byte offsets!)
    // + DTYPE_SCALE_HYB encoded slabs & row-offset pointer tables (all 3 row modes + mixed raw/hybrid).
    uint8_t* d_w1_slab = nullptr; uint8_t* d_s1_slab = nullptr;
    uint8_t* d_w3_slab = nullptr; uint8_t* d_s3_slab = nullptr;
    uint8_t* d_w2_slab = nullptr; uint8_t* d_s2_slab = nullptr;
    uint8_t* d_s1_hyb_slab = nullptr; uint32_t* d_o1_flat = nullptr;
    uint8_t* d_s3_hyb_slab = nullptr; uint32_t* d_o3_flat = nullptr;
    uint8_t* d_s2_hyb_slab = nullptr; uint32_t* d_o2_flat = nullptr;
    const uint8_t**  d_w1_ptrs     = nullptr; const uint8_t**  d_s1_ptrs     = nullptr;
    const uint8_t**  d_w3_ptrs     = nullptr; const uint8_t**  d_s3_ptrs     = nullptr;
    const uint8_t**  d_w2_ptrs     = nullptr; const uint8_t**  d_s2_ptrs     = nullptr;
    const uint8_t**  d_s1_hyb_ptrs = nullptr; const uint32_t** d_s1_offs     = nullptr;
    const uint8_t**  d_s3_hyb_ptrs = nullptr; const uint32_t** d_s3_offs     = nullptr;
    const uint8_t**  d_s2_hyb_ptrs = nullptr; const uint32_t** d_s2_offs     = nullptr;
    bool use_hybrid_scales = false;

    // Completely isolated scratch sets for stock vs M3 + stock-only shared/ticket buffers
    ScratchSet ref{};
    ScratchSet m3{};
    uint32_t*  d_ticket        = nullptr;
    float*     d_sh_scratch_gu = nullptr;
    uint32_t*  d_sh_arrive     = nullptr;
    float*     d_shared_out    = nullptr;

    void init() {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        sm_count = prop.multiProcessorCount;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&s_aux, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_sh, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_in, cudaEventDisableTiming));

        const size_t x_bf16_n = static_cast<size_t>(kMaxM) * kH;
        const size_t x_sc_n   = static_cast<size_t>(kMaxM) * kKBlkH;
        const size_t gw_n     = static_cast<size_t>(kMaxE) * kH;

        CUDA_CHECK(cudaHostAlloc(&h_x_bf16, x_bf16_n * sizeof(__nv_bfloat16), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_x_fp8, x_bf16_n, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_x_sc, x_sc_n, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_gate_w, gw_n * sizeof(__nv_bfloat16), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_gate_b_f32, static_cast<size_t>(kMaxE) * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_gate_b_bf16, static_cast<size_t>(kMaxE) * sizeof(__nv_bfloat16), cudaHostAllocDefault));

        CUDA_CHECK(cudaMalloc(&d_x_bf16, x_bf16_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_x_fp8, x_bf16_n));
        CUDA_CHECK(cudaMalloc(&d_x_sc, x_sc_n));
        CUDA_CHECK(cudaMalloc(&d_gate_w, gw_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_gate_b_f32, static_cast<size_t>(kMaxE) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gate_b_bf16, static_cast<size_t>(kMaxE) * sizeof(__nv_bfloat16)));

        const size_t sh_w_bytes = static_cast<size_t>(kI) * kH;
        const size_t sh_s_bytes = static_cast<size_t>(kKBlkI) * kKBlkH;
        CUDA_CHECK(cudaMalloc(&d_sh_w1, sh_w_bytes));
        CUDA_CHECK(cudaMalloc(&d_sh_s1, sh_s_bytes));
        CUDA_CHECK(cudaMalloc(&d_sh_w3, sh_w_bytes));
        CUDA_CHECK(cudaMalloc(&d_sh_s3, sh_s_bytes));
        CUDA_CHECK(cudaMalloc(&d_sh_w2, sh_w_bytes));
        CUDA_CHECK(cudaMalloc(&d_sh_s2, sh_s_bytes));

        const size_t r_w1_each   = static_cast<size_t>(kI) * (kH / 2);
        const size_t r_s1_each   = static_cast<size_t>(kI) * kKBlkH;
        const size_t r_w2_each   = static_cast<size_t>(kH) * (kI / 2);
        const size_t r_s2_each   = static_cast<size_t>(kH) * kKBlkI;
        const size_t r_s1_stride = r_s1_each + 16u;
        const size_t r_s2_stride = r_s2_each + 16u;

        CUDA_CHECK(cudaMalloc(&d_w1_slab, static_cast<size_t>(kMaxE) * r_w1_each));
        CUDA_CHECK(cudaMalloc(&d_s1_slab, static_cast<size_t>(kMaxE) * r_s1_stride));
        CUDA_CHECK(cudaMalloc(&d_w3_slab, static_cast<size_t>(kMaxE) * r_w1_each));
        CUDA_CHECK(cudaMalloc(&d_s3_slab, static_cast<size_t>(kMaxE) * r_s1_stride));
        CUDA_CHECK(cudaMalloc(&d_w2_slab, static_cast<size_t>(kMaxE) * r_w2_each));
        CUDA_CHECK(cudaMalloc(&d_s2_slab, static_cast<size_t>(kMaxE) * r_s2_stride));

        CUDA_CHECK(cudaMalloc(&d_w1_ptrs, static_cast<size_t>(kMaxE) * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_s1_ptrs, static_cast<size_t>(kMaxE) * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_w3_ptrs, static_cast<size_t>(kMaxE) * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_s3_ptrs, static_cast<size_t>(kMaxE) * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_w2_ptrs, static_cast<size_t>(kMaxE) * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_s2_ptrs, static_cast<size_t>(kMaxE) * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_s1_hyb_ptrs, static_cast<size_t>(kMaxE) * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_s3_hyb_ptrs, static_cast<size_t>(kMaxE) * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_s2_hyb_ptrs, static_cast<size_t>(kMaxE) * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_s1_offs, static_cast<size_t>(kMaxE) * sizeof(uint32_t*)));
        CUDA_CHECK(cudaMalloc(&d_s3_offs, static_cast<size_t>(kMaxE) * sizeof(uint32_t*)));
        CUDA_CHECK(cudaMalloc(&d_s2_offs, static_cast<size_t>(kMaxE) * sizeof(uint32_t*)));

        ref.alloc();
        m3.alloc();
        CUDA_CHECK(cudaMalloc(&d_ticket, static_cast<size_t>(kMaxM) * ((kH + 63) / 64) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_sh_scratch_gu, static_cast<size_t>(kMaxM) * kI * 2u * 8u * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sh_arrive, static_cast<size_t>(kKBlkI) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_sh_arrive, 0, static_cast<size_t>(kKBlkI) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_shared_out, static_cast<size_t>(kMaxM) * kH * sizeof(float)));

        uint32_t rng = 0x13579BDFu;
        auto fill_fp8 = [&](std::vector<uint8_t>& v) {
            for (auto& b : v) {
                uint32_t r = xorshift32(rng);
                uint8_t mag = static_cast<uint8_t>(r & 0x5Fu);
                b = static_cast<uint8_t>(((r & 0x80u) ? 0x80u : 0x00u) | mag);
            }
        };
        auto fill_ue8m0 = [&](std::vector<uint8_t>& v) {
            for (auto& b : v) b = static_cast<uint8_t>(124u + (xorshift32(rng) % 7u));
        };
        auto fill_fp4 = [&](std::vector<uint8_t>& v) {
            for (auto& b : v) b = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
        };

        std::vector<uint8_t> buf_w(sh_w_bytes), buf_s(sh_s_bytes);
        fill_fp8(buf_w); fill_ue8m0(buf_s);
        CUDA_CHECK(cudaMemcpy(d_sh_w1, buf_w.data(), buf_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sh_s1, buf_s.data(), buf_s.size(), cudaMemcpyHostToDevice));
        fill_fp8(buf_w); fill_ue8m0(buf_s);
        CUDA_CHECK(cudaMemcpy(d_sh_w3, buf_w.data(), buf_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sh_s3, buf_s.data(), buf_s.size(), cudaMemcpyHostToDevice));
        fill_fp8(buf_w); fill_ue8m0(buf_s);
        CUDA_CHECK(cudaMemcpy(d_sh_w2, buf_w.data(), buf_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sh_s2, buf_s.data(), buf_s.size(), cudaMemcpyHostToDevice));

        // Build deterministic UE8M0 scales + exact spec-compliant DTYPE_SCALE_HYB encodings
        // using pack constants kScaleRow1Bit (1), kScaleRow2Bit (2), kScaleRowRaw (0), with
        // independently varied mode_shift, base_shift, and raw_mod across S1/S3/S2 so S1 and S3
        // never share metadata, modes, bases, or offsets. Self-validates every blob identically
        // to production `build_scale_hybrid_row_offsets` before uploading!
        auto validate_hyb_blob = [](const uint8_t* enc, size_t nbytes, int rows, int cols,
                                    const uint32_t* expected_offs) -> bool {
            const size_t b1 = (static_cast<size_t>(cols) + 7u) / 8u;
            const size_t b2 = (static_cast<size_t>(cols) + 3u) / 4u;
            size_t off = 0u;
            for (int r = 0; r < rows; ++r) {
                if (off >= nbytes || expected_offs[r] != static_cast<uint32_t>(off)) return false;
                const uint8_t m = enc[off++];
                if (m == ds41::pack::kScaleRow1Bit) {
                    if (nbytes - off < 1u + b1) return false;
                    off += 1u + b1;
                } else if (m == ds41::pack::kScaleRow2Bit) {
                    if (nbytes - off < 1u + b2) return false;
                    off += 1u + b2;
                } else if (m == ds41::pack::kScaleRowRaw) {
                    if (nbytes - off < static_cast<size_t>(cols)) return false;
                    off += static_cast<size_t>(cols);
                } else {
                    return false;
                }
            }
            return off == nbytes;
        };

        auto build_raw_and_hyb_table = [&](
            std::vector<uint8_t>& raw_slab, size_t raw_stride, int rows, int cols,
            int mis_shift, int mode_shift, int base_shift, int raw_expert_shift,
            uint8_t*& d_raw_slab, const uint8_t** d_raw_ptrs,
            uint8_t*& d_hyb_slab, uint32_t*& d_flat_offs,
            const uint8_t** d_hyb_ptrs, const uint32_t** d_offs_ptrs
        ) {
            std::vector<uint8_t> hyb_blob;
            std::vector<uint32_t> flat_offs;
            std::vector<size_t> hyb_base_pos(kMaxE, 0u);
            std::vector<size_t> off_base_pos(kMaxE, 0u);
            std::vector<bool> is_hyb(kMaxE, false);
            const size_t bit1_bytes = (static_cast<size_t>(cols) + 7u) / 8u;
            const size_t bit2_bytes = (static_cast<size_t>(cols) + 3u) / 4u;
            const uint8_t modes[3] = {
                ds41::pack::kScaleRow1Bit,
                ds41::pack::kScaleRow2Bit,
                ds41::pack::kScaleRowRaw,
            };

            for (int e = 0; e < kMaxE; ++e) {
                const size_t mis = static_cast<size_t>((e + mis_shift) & 3);
                uint8_t* raw_e = raw_slab.data() + static_cast<size_t>(e) * raw_stride + mis;
                const bool encode_hyb = (((e + raw_expert_shift) & 15) != 0);
                is_hyb[e] = encode_hyb;
                if (encode_hyb) {
                    hyb_base_pos[e] = hyb_blob.size();
                    off_base_pos[e] = flat_offs.size();
                }
                for (int r = 0; r < rows; ++r) {
                    uint8_t* row_raw = raw_e + static_cast<size_t>(r) * cols;
                    const uint8_t mode = modes[(r + mode_shift + (e & 3)) % 3];
                    const uint8_t base = static_cast<uint8_t>(120u + ((e + r + base_shift) % 9));
                    if (mode == ds41::pack::kScaleRow1Bit) {
                        for (int c = 0; c < cols; ++c) row_raw[c] = static_cast<uint8_t>(base + (xorshift32(rng) & 1u));
                    } else if (mode == ds41::pack::kScaleRow2Bit) {
                        for (int c = 0; c < cols; ++c) row_raw[c] = static_cast<uint8_t>(base + (xorshift32(rng) & 3u));
                    } else {
                        for (int c = 0; c < cols; ++c) row_raw[c] = static_cast<uint8_t>(120u + (xorshift32(rng) % 15u));
                    }
                    if (!encode_hyb) continue;
                    flat_offs.push_back(static_cast<uint32_t>(hyb_blob.size() - hyb_base_pos[e]));
                    hyb_blob.push_back(mode);
                    if (mode == ds41::pack::kScaleRow1Bit) {
                        hyb_blob.push_back(base);
                        const size_t p0 = hyb_blob.size();
                        hyb_blob.resize(p0 + bit1_bytes, 0u);
                        for (int c = 0; c < cols; ++c) {
                            if (row_raw[c] - base) hyb_blob[p0 + (c >> 3)] |= static_cast<uint8_t>(1u << (c & 7));
                        }
                    } else if (mode == ds41::pack::kScaleRow2Bit) {
                        hyb_blob.push_back(base);
                        const size_t p0 = hyb_blob.size();
                        hyb_blob.resize(p0 + bit2_bytes, 0u);
                        for (int c = 0; c < cols; ++c) {
                            const uint8_t d = static_cast<uint8_t>((row_raw[c] - base) & 3u);
                            hyb_blob[p0 + (c >> 2)] |= static_cast<uint8_t>(d << ((c & 3) * 2));
                        }
                    } else {
                        hyb_blob.insert(hyb_blob.end(), row_raw, row_raw + cols);
                    }
                }
                if (encode_hyb) {
                    const size_t e_bytes = hyb_blob.size() - hyb_base_pos[e];
                    if (!validate_hyb_blob(hyb_blob.data() + hyb_base_pos[e], e_bytes, rows, cols,
                                           flat_offs.data() + off_base_pos[e])) {
                        std::fprintf(stderr, "FAIL: generated hybrid blob failed spec validation at e=%d\n", e);
                        std::exit(1);
                    }
                }
            }

            CUDA_CHECK(cudaMemcpy(d_raw_slab, raw_slab.data(), raw_slab.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_hyb_slab, hyb_blob.size()));
            CUDA_CHECK(cudaMemcpy(d_hyb_slab, hyb_blob.data(), hyb_blob.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_flat_offs, flat_offs.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy(d_flat_offs, flat_offs.data(), flat_offs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

            std::vector<const uint8_t*> p_raw(kMaxE), p_hyb(kMaxE);
            std::vector<const uint32_t*> p_offs(kMaxE, nullptr);
            for (int e = 0; e < kMaxE; ++e) {
                const size_t mis = static_cast<size_t>((e + mis_shift) & 3);
                p_raw[e] = d_raw_slab + static_cast<size_t>(e) * raw_stride + mis;
                if (is_hyb[e]) {
                    p_hyb[e]  = d_hyb_slab + hyb_base_pos[e];
                    p_offs[e] = d_flat_offs + off_base_pos[e];
                } else {
                    p_hyb[e]  = p_raw[e];
                    p_offs[e] = nullptr;
                }
            }
            CUDA_CHECK(cudaMemcpy(d_raw_ptrs, p_raw.data(), p_raw.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_hyb_ptrs, p_hyb.data(), p_hyb.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_offs_ptrs, p_offs.data(), p_offs.size() * sizeof(uint32_t*), cudaMemcpyHostToDevice));
        };

        std::vector<uint8_t> rw1(static_cast<size_t>(kMaxE) * r_w1_each);
        std::vector<uint8_t> rs1(static_cast<size_t>(kMaxE) * r_s1_stride, 127u);
        std::vector<uint8_t> rw3(static_cast<size_t>(kMaxE) * r_w1_each);
        std::vector<uint8_t> rs3(static_cast<size_t>(kMaxE) * r_s1_stride, 127u);
        std::vector<uint8_t> rw2(static_cast<size_t>(kMaxE) * r_w2_each);
        std::vector<uint8_t> rs2(static_cast<size_t>(kMaxE) * r_s2_stride, 127u);
        fill_fp4(rw1); fill_fp4(rw3); fill_fp4(rw2);
        CUDA_CHECK(cudaMemcpy(d_w1_slab, rw1.data(), rw1.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w3_slab, rw3.data(), rw3.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w2_slab, rw2.data(), rw2.size(), cudaMemcpyHostToDevice));

        std::vector<const uint8_t*> pw1(kMaxE), pw3(kMaxE), pw2(kMaxE);
        for (int e = 0; e < kMaxE; ++e) {
            pw1[e] = d_w1_slab + static_cast<size_t>(e) * r_w1_each;
            pw3[e] = d_w3_slab + static_cast<size_t>(e) * r_w1_each;
            pw2[e] = d_w2_slab + static_cast<size_t>(e) * r_w2_each;
        }
        CUDA_CHECK(cudaMemcpy(d_w1_ptrs, pw1.data(), pw1.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w3_ptrs, pw3.data(), pw3.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w2_ptrs, pw2.data(), pw2.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));

        build_raw_and_hyb_table(rs1, r_s1_stride, kI, kKBlkH, /*mis=*/0, /*mode=*/0, /*base=*/0, /*raw_mod=*/0,
            d_s1_slab, d_s1_ptrs, d_s1_hyb_slab, d_o1_flat, d_s1_hyb_ptrs, d_s1_offs);
        build_raw_and_hyb_table(rs3, r_s1_stride, kI, kKBlkH, /*mis=*/1, /*mode=*/1, /*base=*/3, /*raw_mod=*/5,
            d_s3_slab, d_s3_ptrs, d_s3_hyb_slab, d_o3_flat, d_s3_hyb_ptrs, d_s3_offs);
        build_raw_and_hyb_table(rs2, r_s2_stride, kH, kKBlkI, /*mis=*/2, /*mode=*/2, /*base=*/6, /*raw_mod=*/11,
            d_s2_slab, d_s2_ptrs, d_s2_hyb_slab, d_o2_flat, d_s2_hyb_ptrs, d_s2_offs);

        // Explicit initialization boundary before any nonblocking-stream launch.
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    enum class Pattern {
        Distinct,       // 3 distinct experts per token -> high n_act (up to 3*M)
        AllSharedThree, // All M tokens pick the exact same 3 experts -> n_act == 3
        NanRepair,      // Isolated NaN scores -> triggers canonical {0, 1, 2} repair
        InfScores,      // Isolated +Inf / -Inf scores (ZERO NaN anywhere in gate_w!)
        SixWayTie,      // Isolated finite 6-way tie at score 2.0f with zero bias
    };

    void fill_x_fp8_host(int M, int seed) {
        uint32_t rng = 0x2468ACE1u ^ static_cast<uint32_t>(seed * 2654435761u);
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < kH; ++c) {
                uint32_t r = xorshift32(rng);
                uint8_t mag = static_cast<uint8_t>(r & 0x5Fu);
                h_x_fp8[static_cast<size_t>(m) * kH + c] =
                    static_cast<uint8_t>(((r & 0x80u) ? 0x80u : 0x00u) | mag);
            }
            for (int kb = 0; kb < kKBlkH; ++kb) {
                h_x_sc[static_cast<size_t>(m) * kKBlkH + kb] = static_cast<uint8_t>(124u + (xorshift32(rng) % 7u));
            }
        }
    }

    void stage_inputs_async(int M, int E_mtp, int seed, Pattern pat) {
        fill_x_fp8_host(M, seed);
        std::memset(h_x_bf16, 0, static_cast<size_t>(M) * kH * sizeof(__nv_bfloat16));
        std::memset(h_gate_w, 0, static_cast<size_t>(E_mtp) * kH * sizeof(__nv_bfloat16));

        for (int e = 0; e < E_mtp; ++e) {
            const float b = (pat == Pattern::SixWayTie) ? 0.0f : (0.01f * static_cast<float>((e % 7) - 3));
            h_gate_b_f32[e]  = b;
            h_gate_b_bf16[e] = float_to_bf16(b);
        }

        // Place each token's unit activation at a seed-varying column so BF16 router inputs vary too.
        const int col_base = ((seed & 15) * 16);
        for (int m = 0; m < M; ++m) {
            const int col = col_base + m;
            h_x_bf16[static_cast<size_t>(m) * kH + col] = float_to_bf16(1.0f);
            if (pat == Pattern::Distinct) {
                const int base = (seed * 5 + m * 3) % E_mtp;
                for (int k = 0; k < 3; ++k) {
                    const int e = (base + k) % E_mtp;
                    h_gate_w[static_cast<size_t>(e) * kH + col] = float_to_bf16(5.0f - 0.5f * k);
                }
            } else if (pat == Pattern::AllSharedThree) {
                const int e0 = (seed + 1) % E_mtp;
                const int e1 = (seed + 3) % E_mtp;
                const int e2 = (seed + 5) % E_mtp;
                h_gate_w[static_cast<size_t>(e0) * kH + col] = float_to_bf16(6.0f);
                h_gate_w[static_cast<size_t>(e1) * kH + col] = float_to_bf16(5.0f);
                h_gate_w[static_cast<size_t>(e2) * kH + col] = float_to_bf16(4.0f);
            } else if (pat == Pattern::NanRepair) {
                // Isolated NaN launch: every token gets NaN scores -> repairs to {0, 1, 2}.
                const float qnan = std::numeric_limits<float>::quiet_NaN();
                for (int e = 0; e < E_mtp; ++e) {
                    h_gate_w[static_cast<size_t>(e) * kH + col] = float_to_bf16(qnan);
                }
            } else if (pat == Pattern::InfScores) {
                // Isolated +/-Inf launch (ZERO NaNs and ZERO 0*Inf products!):
                // All M tokens activate the SAME single column `col_base` with 1.0f so no token
                // multiplies 0.0f * (+/-Inf).
                h_x_bf16[static_cast<size_t>(m) * kH + col] = float_to_bf16(0.0f);
                h_x_bf16[static_cast<size_t>(m) * kH + col_base] = float_to_bf16(1.0f);
                if (m == 0) {
                    h_gate_w[static_cast<size_t>(0) * kH + col_base] = float_to_bf16(std::numeric_limits<float>::infinity());
                    h_gate_w[static_cast<size_t>(1) * kH + col_base] = float_to_bf16(3.0f);
                    h_gate_w[static_cast<size_t>(2) * kH + col_base] = float_to_bf16(2.0f);
                    h_gate_w[static_cast<size_t>(E_mtp - 1) * kH + col_base] = float_to_bf16(-std::numeric_limits<float>::infinity());
                }
            } else {
                // Isolated SixWayTie (finite, zero bias): experts {2, 3, 4, 5, 6, 7} tied at 2.0f -> lowest 3 {2, 3, 4} win.
                const int tie_start = (E_mtp >= 8) ? 2 : 0;
                const int tie_end   = (tie_start + 6 <= E_mtp) ? (tie_start + 6) : E_mtp;
                for (int e = tie_start; e < tie_end; ++e) {
                    h_gate_w[static_cast<size_t>(e) * kH + col] = float_to_bf16(2.0f);
                }
            }
        }

        CUDA_CHECK(cudaMemcpyAsync(d_x_bf16, h_x_bf16, static_cast<size_t>(M) * kH * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_x_fp8, h_x_fp8, static_cast<size_t>(M) * kH, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_x_sc, h_x_sc, static_cast<size_t>(M) * kKBlkH, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_gate_w, h_gate_w, static_cast<size_t>(E_mtp) * kH * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_gate_b_f32, h_gate_b_f32, static_cast<size_t>(E_mtp) * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_gate_b_bf16, h_gate_b_bf16, static_cast<size_t>(E_mtp) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    }

    // Configures FIXED gate weights encoding AllSharedThree in cols 0..7 and Distinct (n_act=24)
    // in cols 8..15 so CUDA Graph replay varies ONLY d_x_bf16/d_x_fp8/d_x_sc (R3 P2-1)!
    void stage_fixed_graph_gate_weights(int E_mtp) {
        std::memset(h_gate_w, 0, static_cast<size_t>(E_mtp) * kH * sizeof(__nv_bfloat16));
        for (int e = 0; e < E_mtp; ++e) {
            const float b = 0.01f * static_cast<float>((e % 7) - 3);
            h_gate_b_f32[e]  = b;
            h_gate_b_bf16[e] = float_to_bf16(b);
        }
        // Columns 0..kMaxM-1: all tokens route to {1, 3, 5} -> n_active == 3.
        for (int m = 0; m < kMaxM; ++m) {
            h_gate_w[static_cast<size_t>(1) * kH + m] = float_to_bf16(6.0f);
            h_gate_w[static_cast<size_t>(3) * kH + m] = float_to_bf16(5.0f);
            h_gate_w[static_cast<size_t>(5) * kH + m] = float_to_bf16(4.0f);
        }
        // Columns kMaxM..2*kMaxM-1: token m routes to {m*3, m*3+1, m*3+2} -> M*3 distinct experts.
        for (int m = 0; m < kMaxM; ++m) {
            const int col = kMaxM + m;
            for (int k = 0; k < 3; ++k) {
                const int e = (m * 3 + k) % E_mtp;
                h_gate_w[static_cast<size_t>(e) * kH + col] = float_to_bf16(6.0f - 0.5f * k);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_gate_w, h_gate_w, static_cast<size_t>(E_mtp) * kH * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_gate_b_f32, h_gate_b_f32, static_cast<size_t>(E_mtp) * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_gate_b_bf16, h_gate_b_bf16, static_cast<size_t>(E_mtp) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    }

    // Updates ONLY d_x_bf16, d_x_fp8, d_x_sc (keeping d_gate_w fixed!) to select n_act=3 vs n_act=M*3.
    void stage_graph_x_only_async(int M, int seed, bool high_active) {
        fill_x_fp8_host(M, seed);
        std::memset(h_x_bf16, 0, static_cast<size_t>(M) * kH * sizeof(__nv_bfloat16));
        const int col_off = high_active ? kMaxM : 0;
        for (int m = 0; m < M; ++m) {
            h_x_bf16[static_cast<size_t>(m) * kH + col_off + m] = float_to_bf16(1.0f);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_x_bf16, h_x_bf16, static_cast<size_t>(M) * kH * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_x_fp8, h_x_fp8, static_cast<size_t>(M) * kH, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_x_sc, h_x_sc, static_cast<size_t>(M) * kKBlkH, cudaMemcpyHostToDevice, stream));
    }

    void run_stock(int M, int E_mtp, uint32_t bias_dtype,
                   bool hyb_s1, bool hyb_s3, bool hyb_s2) {
        const void* d_bias = (bias_dtype == ds41::pack::DTYPE_BF16)
            ? static_cast<const void*>(d_gate_b_bf16)
            : static_cast<const void*>(d_gate_b_f32);
        const uint8_t* const*  s1p = hyb_s1 ? d_s1_hyb_ptrs : d_s1_ptrs;
        const uint32_t* const* s1o = hyb_s1 ? d_s1_offs     : nullptr;
        const uint8_t* const*  s3p = hyb_s3 ? d_s3_hyb_ptrs : d_s3_ptrs;
        const uint32_t* const* s3o = hyb_s3 ? d_s3_offs     : nullptr;
        const uint8_t* const*  s2p = hyb_s2 ? d_s2_hyb_ptrs : d_s2_ptrs;
        const uint32_t* const* s2o = hyb_s2 ? d_s2_offs     : nullptr;
        CUDA_CHECK(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(M) * ((kH + 63) / 64) * sizeof(uint32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_sh_arrive, 0, static_cast<size_t>(kKBlkI) * sizeof(uint32_t), stream));
        ds41::dspark_body_opt::launch_dspark_moe_sublayer_fast(
            d_x_bf16, d_x_fp8, d_x_sc,
            d_gate_w, d_bias, bias_dtype,
            d_sh_w1, d_sh_s1, d_sh_w3, d_sh_s3, d_sh_w2, d_sh_s2,
            d_w1_ptrs, s1p, s1o,
            d_w3_ptrs, s3p, s3o,
            d_w2_ptrs, s2p, s2o,
            ref.d_router_raw, ref.d_router_eids, ref.d_router_rw,
            ref.d_act_exp, ref.d_exp_off, ref.d_exp_rows,
            ref.d_pair_rw, ref.d_tok_pairs, ref.d_pair_slot,
            ref.d_nact, ref.d_work_ctr, d_ticket,
            d_sh_scratch_gu, d_sh_arrive,
            ref.d_sh_act, ref.d_sh_sc, d_shared_out,
            ref.d_r_act, ref.d_r_sc,
            ref.d_out,
            /*run_shared=*/true, M, E_mtp, kI, kI, kH, sm_count,
            stream, s_aux, ev_in, ev_sh);
    }

    void run_stock(int M, int E_mtp, uint32_t bias_dtype) {
        run_stock(M, E_mtp, bias_dtype, use_hybrid_scales, use_hybrid_scales, use_hybrid_scales);
    }

    cudaError_t launch_m3(int M, int E_mtp, uint32_t bias_dtype, bool use_pdl,
                          bool hyb_s1, bool hyb_s3, bool hyb_s2,
                          ds41::dspark_body_opt::DsparkW2DirectMrSink sink = {}) {
        const void* d_bias = (bias_dtype == ds41::pack::DTYPE_BF16)
            ? static_cast<const void*>(d_gate_b_bf16)
            : static_cast<const void*>(d_gate_b_f32);
        const uint8_t* const*  s1p = hyb_s1 ? d_s1_hyb_ptrs : d_s1_ptrs;
        const uint32_t* const* s1o = hyb_s1 ? d_s1_offs     : nullptr;
        const uint8_t* const*  s3p = hyb_s3 ? d_s3_hyb_ptrs : d_s3_ptrs;
        const uint32_t* const* s3o = hyb_s3 ? d_s3_offs     : nullptr;
        const uint8_t* const*  s2p = hyb_s2 ? d_s2_hyb_ptrs : d_s2_ptrs;
        const uint32_t* const* s2o = hyb_s2 ? d_s2_offs     : nullptr;
        return ds41::dspark_body_opt::launch_dspark_moe_m3_pdl(
            d_x_bf16, d_x_fp8, d_x_sc,
            d_gate_w, d_bias, bias_dtype,
            d_sh_w1, d_sh_s1, d_sh_w3, d_sh_s3, d_sh_w2, d_sh_s2,
            d_w1_ptrs, s1p, s1o, d_w3_ptrs, s3p, s3o, d_w2_ptrs, s2p, s2o,
            m3.d_router_raw, m3.d_router_eids, m3.d_router_rw,
            m3.d_act_exp, m3.d_exp_off, m3.d_exp_rows,
            m3.d_pair_rw, m3.d_tok_pairs, m3.d_pair_slot, m3.d_nact, m3.d_work_ctr,
            m3.d_sh_act, m3.d_sh_sc, m3.d_r_act, m3.d_r_sc,
            m3.d_out, M, E_mtp, kI, kH, sm_count, use_pdl, stream, sink);
    }

    void run_m3(int M, int E_mtp, uint32_t bias_dtype, bool use_pdl,
                bool hyb_s1, bool hyb_s3, bool hyb_s2,
                ds41::dspark_body_opt::DsparkW2DirectMrSink sink = {}) {
        CUDA_CHECK(launch_m3(M, E_mtp, bias_dtype, use_pdl, hyb_s1, hyb_s3, hyb_s2, sink));
    }

    void run_m3(int M, int E_mtp, uint32_t bias_dtype, bool use_pdl,
                ds41::dspark_body_opt::DsparkW2DirectMrSink sink = {}) {
        run_m3(M, E_mtp, bias_dtype, use_pdl, use_hybrid_scales, use_hybrid_scales, use_hybrid_scales, sink);
    }

    static bool bytes_equal(const void* d_a, const void* d_b, size_t nbytes, const char* tag) {
        std::vector<uint8_t> ha(nbytes), hb(nbytes);
        CUDA_CHECK(cudaMemcpy(ha.data(), d_a, nbytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hb.data(), d_b, nbytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(ha.data(), hb.data(), nbytes) != 0) {
            size_t diffs = 0;
            for (size_t i = 0; i < nbytes; ++i) {
                if (ha[i] != hb[i]) ++diffs;
            }
            std::fprintf(stderr, "FAIL: bitwise mismatch on %s (%zu/%zu bytes differ)\n", tag, diffs, nbytes);
            return false;
        }
        return true;
    }

    // Compares EVERY full-range intermediate buffer AND final FP32 output bitwise (R3 P2-3).
    bool verify_all_bitwise(int M, int E_mtp, bool check_final_out = true) const {
        if (!bytes_equal(ref.d_router_raw, m3.d_router_raw,
                         static_cast<size_t>(M) * static_cast<size_t>(E_mtp) * sizeof(float), "router_raw")) return false;
        int32_t ref_nact = -1, m3_nact = -2;
        CUDA_CHECK(cudaMemcpy(&ref_nact, ref.d_nact, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&m3_nact, m3.d_nact, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (ref_nact != m3_nact || ref_nact < 1 || ref_nact > E_mtp) {
            std::fprintf(stderr, "FAIL: n_active mismatch ref=%d m3=%d\n", ref_nact, m3_nact);
            return false;
        }
        const size_t n_pairs = static_cast<size_t>(M) * kTopK;
        if (!bytes_equal(ref.d_router_eids, m3.d_router_eids, n_pairs * sizeof(int32_t), "router_eids")) return false;
        if (!bytes_equal(ref.d_router_rw,   m3.d_router_rw,   n_pairs * sizeof(float), "router_rw")) return false;
        // Check FULL defined CSR ranges active_exp[0..E_mtp-1] and expert_offs[0..E_mtp].
        if (!bytes_equal(ref.d_act_exp,     m3.d_act_exp,     static_cast<size_t>(E_mtp) * sizeof(int32_t), "active_exp_full")) return false;
        if (!bytes_equal(ref.d_exp_off,     m3.d_exp_off,     static_cast<size_t>(E_mtp + 1) * sizeof(int32_t), "expert_offs_full")) return false;
        if (!bytes_equal(ref.d_exp_rows,    m3.d_exp_rows,    n_pairs * sizeof(int32_t), "expert_rows")) return false;
        if (!bytes_equal(ref.d_pair_rw,     m3.d_pair_rw,     n_pairs * sizeof(float), "pair_rw")) return false;
        if (!bytes_equal(ref.d_tok_pairs,   m3.d_tok_pairs,   n_pairs * sizeof(int32_t), "tok_to_pairs")) return false;
        if (!bytes_equal(ref.d_pair_slot,   m3.d_pair_slot,   n_pairs, "pair_slot")) return false;
        if (!bytes_equal(ref.d_sh_act,      m3.d_sh_act,      static_cast<size_t>(M) * kI, "sh_act_fp8")) return false;
        if (!bytes_equal(ref.d_sh_sc,       m3.d_sh_sc,       static_cast<size_t>(M) * kKBlkI, "sh_act_sc")) return false;
        if (!bytes_equal(ref.d_r_act,       m3.d_r_act,       n_pairs * kI, "r_act_fp8")) return false;
        if (!bytes_equal(ref.d_r_sc,        m3.d_r_sc,        n_pairs * kKBlkI, "r_act_sc")) return false;
        if (check_final_out) {
            if (!bytes_equal(ref.d_out, m3.d_out, static_cast<size_t>(M) * kH * sizeof(float), "out_f32")) return false;
        }
        return true;
    }

    // Independently verifies expected routing behavior on NanRepair / InfScores / SixWayTie (R4 P1-3, P2-1).
    bool verify_pattern_expectations(int M, int E_mtp, Pattern pat) const {
        std::vector<float> raw(static_cast<size_t>(M) * static_cast<size_t>(E_mtp));
        std::vector<int32_t> eids(static_cast<size_t>(M) * kTopK);
        std::vector<float> rw(static_cast<size_t>(M) * kTopK);
        CUDA_CHECK(cudaMemcpy(raw.data(), m3.d_router_raw, raw.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(eids.data(), m3.d_router_eids, eids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(rw.data(), m3.d_router_rw, rw.size() * sizeof(float), cudaMemcpyDeviceToHost));

        auto fbits = [](float x) -> uint32_t {
            uint32_t b = 0u;
            std::memcpy(&b, &x, sizeof(b));
            return b;
        };

        if (pat == Pattern::NanRepair) {
            for (int m = 0; m < M; ++m) {
                if (!std::isnan(raw[static_cast<size_t>(m) * E_mtp])) {
                    std::fprintf(stderr, "FAIL: NanRepair row %d did not produce NaN raw score\n", m);
                    return false;
                }
                if (eids[m * 3 + 0] != 0 || eids[m * 3 + 1] != 1 || eids[m * 3 + 2] != 2 ||
                    rw[m * 3 + 0] != 0.0f || rw[m * 3 + 1] != 0.0f || rw[m * 3 + 2] != 0.0f) {
                    std::fprintf(stderr, "FAIL: NanRepair row %d expected {0,1,2} w=0 got {%d,%d,%d} w={%g,%g,%g}\n",
                                 m, eids[m * 3 + 0], eids[m * 3 + 1], eids[m * 3 + 2],
                                 rw[m * 3 + 0], rw[m * 3 + 1], rw[m * 3 + 2]);
                    return false;
                }
            }
        } else if (pat == Pattern::InfScores) {
            for (float v : raw) {
                if (std::isnan(v)) {
                    std::fprintf(stderr, "FAIL: InfScores raw score unexpectedly contaminated by NaN\n");
                    return false;
                }
            }
            for (int m = 0; m < M; ++m) {
                // Router applies sqrtf(softplus(v)) before storing raw scores:
                //   +Inf -> +Inf, -Inf -> +0.0f, and nonfinite denom triggers zeroed weights!
                const float s0 = raw[static_cast<size_t>(m) * E_mtp + 0];
                const float sl = raw[static_cast<size_t>(m) * E_mtp + (E_mtp - 1)];
                if (!std::isinf(s0) || s0 < 0.0f || sl != 0.0f) {
                    std::fprintf(stderr, "FAIL: InfScores row %d expected (+Inf, 0.0f) got (%g, %g)\n", m, s0, sl);
                    return false;
                }
                if (eids[m * 3 + 0] != 0 || eids[m * 3 + 1] != 1 || eids[m * 3 + 2] != 2 ||
                    rw[m * 3 + 0] != 0.0f || rw[m * 3 + 1] != 0.0f || rw[m * 3 + 2] != 0.0f) {
                    std::fprintf(stderr, "FAIL: InfScores row %d expected {0,1,2} w=0 got {%d,%d,%d} w={%g,%g,%g}\n",
                                 m, eids[m * 3 + 0], eids[m * 3 + 1], eids[m * 3 + 2],
                                 rw[m * 3 + 0], rw[m * 3 + 1], rw[m * 3 + 2]);
                    return false;
                }
            }
        } else if (pat == Pattern::SixWayTie) {
            for (float v : raw) {
                if (!std::isfinite(v)) {
                    std::fprintf(stderr, "FAIL: SixWayTie raw score unexpectedly non-finite\n");
                    return false;
                }
            }
            const int t0 = (E_mtp >= 8) ? 2 : 0;
            const int t1 = (t0 + 6 <= E_mtp) ? (t0 + 6) : E_mtp;
            for (int m = 0; m < M; ++m) {
                const float tied_val = raw[static_cast<size_t>(m) * E_mtp + t0];
                const uint32_t tied_bits = fbits(tied_val);
                for (int e = 0; e < E_mtp; ++e) {
                    const float sv = raw[static_cast<size_t>(m) * E_mtp + e];
                    if (e >= t0 && e < t1) {
                        if (fbits(sv) != tied_bits) {
                            std::fprintf(stderr, "FAIL: SixWayTie row %d expert %d score not bitwise-equal\n", m, e);
                            return false;
                        }
                    } else if (!(tied_val > sv)) {
                        std::fprintf(stderr, "FAIL: SixWayTie row %d non-tied expert %d not strictly below tied score\n", m, e);
                        return false;
                    }
                }
                if (eids[m * 3 + 0] != t0 || eids[m * 3 + 1] != t0 + 1 || eids[m * 3 + 2] != t0 + 2) {
                    std::fprintf(stderr, "FAIL: SixWayTie row %d expected {%d,%d,%d} got {%d,%d,%d}\n",
                                 m, t0, t0 + 1, t0 + 2, eids[m * 3 + 0], eids[m * 3 + 1], eids[m * 3 + 2]);
                    return false;
                }
            }
        }
        return true;
    }

    ~M3GpuFixture() {
        ref.free_all();
        m3.free_all();
        cudaFree(d_ticket);
        cudaFree(d_sh_scratch_gu);
        cudaFree(d_sh_arrive);
        cudaFree(d_shared_out);
        cudaFree(d_w1_ptrs); cudaFree(d_s1_ptrs);
        cudaFree(d_w3_ptrs); cudaFree(d_s3_ptrs);
        cudaFree(d_w2_ptrs); cudaFree(d_s2_ptrs);
        cudaFree(d_s1_hyb_ptrs); cudaFree(d_s1_offs);
        cudaFree(d_s3_hyb_ptrs); cudaFree(d_s3_offs);
        cudaFree(d_s2_hyb_ptrs); cudaFree(d_s2_offs);
        cudaFree(d_s1_hyb_slab); cudaFree(d_o1_flat);
        cudaFree(d_s3_hyb_slab); cudaFree(d_o3_flat);
        cudaFree(d_s2_hyb_slab); cudaFree(d_o2_flat);
        cudaFree(d_w1_slab); cudaFree(d_s1_slab);
        cudaFree(d_w3_slab); cudaFree(d_s3_slab);
        cudaFree(d_w2_slab); cudaFree(d_s2_slab);
        cudaFree(d_sh_w1); cudaFree(d_sh_s1);
        cudaFree(d_sh_w3); cudaFree(d_sh_s3);
        cudaFree(d_sh_w2); cudaFree(d_sh_s2);
        cudaFree(d_x_bf16); cudaFree(d_x_fp8); cudaFree(d_x_sc);
        cudaFree(d_gate_w); cudaFree(d_gate_b_f32); cudaFree(d_gate_b_bf16);
        cudaFreeHost(h_x_bf16); cudaFreeHost(h_x_fp8); cudaFreeHost(h_x_sc);
        cudaFreeHost(h_gate_w); cudaFreeHost(h_gate_b_f32); cudaFreeHost(h_gate_b_bf16);
        if (ev_in) cudaEventDestroy(ev_in);
        if (ev_sh) cudaEventDestroy(ev_sh);
        if (s_aux) cudaStreamDestroy(s_aux);
        if (stream) cudaStreamDestroy(stream);
    }
};

bool run_direct_mr_suite(M3GpuFixture& fx, uint64_t initial_seq, const char* label) {
    ds41::comm::GpuDirectRingControl* h_ctrl = nullptr;
    ds41::comm::GpuDirectRingControl* d_ctrl = nullptr;
    ds41::comm::GpuRingDevState* d_ds = nullptr;
    ds41::wormhole::WormholeSharedWaveSync* d_ws = nullptr;
    uint64_t* h_poll_entered = nullptr;
    uint64_t* d_poll_entered = nullptr;
    float* h_tx[ds41::comm::kGpuDirectRingSlots]{};
    float* d_tx[ds41::comm::kGpuDirectRingSlots]{};

    CUDA_CHECK(cudaHostAlloc(&h_ctrl, sizeof(*h_ctrl), cudaHostAllocMapped));
    std::memset(h_ctrl, 0, sizeof(*h_ctrl));
    h_ctrl->initial_seq = initial_seq;
    h_ctrl->gpu_seq_counter = initial_seq;
    for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) {
        h_ctrl->slots[s].gpu_ready_seq = initial_seq;
        h_ctrl->slots[s].send_done_seq = initial_seq;
    }
    CUDA_CHECK(cudaHostGetDevicePointer(&d_ctrl, h_ctrl, 0));

    CUDA_CHECK(cudaHostAlloc(&h_poll_entered, sizeof(uint64_t), cudaHostAllocMapped));
    *h_poll_entered = initial_seq ^ 0x5555555555555555ULL;
    CUDA_CHECK(cudaHostGetDevicePointer(&d_poll_entered, h_poll_entered, 0));
    CUDA_CHECK(cudaMemcpyToSymbol(ds41::comm::ds41_ring_test_poll_entered_ptr, &d_poll_entered, sizeof(uint64_t*)));

    CUDA_CHECK(cudaMalloc(&d_ds, sizeof(*d_ds)));
    CUDA_CHECK(cudaMalloc(&d_ws, sizeof(*d_ws)));
    CUDA_CHECK(cudaMemset(d_ws, 0, sizeof(*d_ws)));

    ds41::comm::GpuRingDevState h_ds{};
    h_ds.initial_seq            = initial_seq;
    h_ds.gpu_seq_counter        = initial_seq;
    h_ds.direct_mr_credit_seq   = initial_seq;
    h_ds.direct_mr_credit_claim = initial_seq;
    h_ds.direct_mr_enabled      = 1u;
    for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) {
        CUDA_CHECK(cudaHostAlloc(&h_tx[s], static_cast<size_t>(kMaxM) * kH * sizeof(float), cudaHostAllocMapped));
        std::memset(h_tx[s], 0, static_cast<size_t>(kMaxM) * kH * sizeof(float));
        CUDA_CHECK(cudaHostGetDevicePointer(&d_tx[s], h_tx[s], 0));
        h_ds.tx_buf[s] = reinterpret_cast<uint8_t*>(d_tx[s]);
    }
    CUDA_CHECK(cudaMemcpy(d_ds, &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    auto wait_for_poll_entry_and_check_withheld = [&](
        uint64_t expected_seq, uint32_t sidx, uint64_t seq_before, uint64_t ready_before,
        size_t tx_bytes, std::atomic<bool>& hook_ok
    ) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (__atomic_load_n(h_poll_entered, __ATOMIC_ACQUIRE) != expected_seq) {
            if (std::chrono::steady_clock::now() >= deadline) {
                __atomic_store_n(&h_ctrl->fault, 1u, __ATOMIC_RELEASE);
                std::fprintf(stderr, "FAIL [%s]: watchdog timed out waiting for credit-poll entry seq=%llu\n",
                             label, static_cast<unsigned long long>(expected_seq));
                hook_ok.store(false, std::memory_order_release);
                return;
            }
            std::this_thread::yield();
        }
        // Deterministically verified GPU is inside the withheld-credit poll loop!
        // Verify TX canary and publication state are UNTOUCHED while credit is withheld (R3 P1-3).
        const uint8_t* tx_u8 = reinterpret_cast<const uint8_t*>(h_tx[sidx]);
        for (size_t i = 0; i < tx_bytes; ++i) {
            if (tx_u8[i] != 0x5Cu) {
                __atomic_store_n(&h_ctrl->fault, 1u, __ATOMIC_RELEASE);
                std::fprintf(stderr, "FAIL [%s]: TX written before credit released (byte %zu)\n", label, i);
                hook_ok.store(false, std::memory_order_release);
                return;
            }
        }
        if (__atomic_load_n(&h_ctrl->slots[sidx].gpu_ready_seq, __ATOMIC_ACQUIRE) != ready_before ||
            __atomic_load_n(&h_ctrl->gpu_seq_counter, __ATOMIC_ACQUIRE) != seq_before) {
            __atomic_store_n(&h_ctrl->fault, 1u, __ATOMIC_RELEASE);
            std::fprintf(stderr, "FAIL [%s]: doorbell advanced while credit withheld\n", label);
            hook_ok.store(false, std::memory_order_release);
            return;
        }
        hook_ok.store(true, std::memory_order_release);
    };

    // Bounded completion watchdog covering EVERY Direct-MR launch (including step 3 rollover,
    // follower election, and pre-granted fault) so a deadlock regression can never hang (R5 P2-2).
    auto run_m3_with_watchdog = [&](int M, const ds41::dspark_body_opt::DsparkW2DirectMrSink& sink, const char* stage) -> bool {
        std::atomic<bool> done{false};
        std::atomic<bool> timed_out{false};
        std::thread wd([&]() {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!done.load(std::memory_order_acquire)) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    timed_out.store(true, std::memory_order_release);
                    __atomic_store_n(&h_ctrl->fault, 1u, __ATOMIC_RELEASE);
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
        fx.run_m3(M, 128, ds41::pack::DTYPE_F32, true, sink);
        CUDA_CHECK(cudaStreamSynchronize(fx.stream));
        done.store(true, std::memory_order_release);
        wd.join();
        if (timed_out.load(std::memory_order_acquire)) {
            std::fprintf(stderr, "FAIL [%s]: Direct-MR launch watchdog timeout at %s\n", label, stage);
            return false;
        }
        return true;
    };

    // 1. 6-step full slot rotation (seq = init+1 .. init+6, crossing kGpuDirectRingSlots=3)
    //    covering BOTH M_TILE=8 (M=2, 6) AND M_TILE=16 (M=9, 15, 16) across both Direct-MR ops,
    //    with deterministic poll-entry handshake & withheld-TX-canary verification on steps 4..6.
    const ds41::comm::GpuDirectRingOp ops[2] = {
        ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP,
        ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND,
    };
    const int rot_ms[6] = {2, 6, 9, 15, 16, 16};
    for (int step = 1; step <= 6; ++step) {
        const int M = rot_ms[step - 1];
        const auto op = ops[step & 1];
        const uint64_t seq_before   = initial_seq + static_cast<uint64_t>(step - 1);
        const uint64_t expected_seq = initial_seq + static_cast<uint64_t>(step);
        const uint32_t sidx         = ds41::comm::ring_slot_index(expected_seq, initial_seq);
        const uint64_t ready_before = h_ctrl->slots[sidx].gpu_ready_seq;
        const size_t   tx_bytes     = static_cast<size_t>(M) * kH * sizeof(float);

        fx.stage_inputs_async(M, 128, 700 + step, M3GpuFixture::Pattern::Distinct);
        fx.ref.poison_async(fx.stream, 0x5A);
        fx.run_stock(M, 128, ds41::pack::DTYPE_F32);
        fx.m3.poison_async(fx.stream, 0xA5);
        CUDA_CHECK(cudaStreamSynchronize(fx.stream));

        std::atomic<bool> hook_ok{true};
        std::thread credit_releaser;
        if (step > static_cast<int>(ds41::comm::kGpuDirectRingSlots)) {
            std::memset(h_tx[sidx], 0x5C, tx_bytes);
            __atomic_store_n(h_poll_entered, expected_seq ^ 0x5555555555555555ULL, __ATOMIC_RELEASE);
            const uint64_t prev_seq = expected_seq - ds41::comm::kGpuDirectRingSlots;
            credit_releaser = std::thread([&, expected_seq, sidx, seq_before, ready_before, tx_bytes, prev_seq]() {
                wait_for_poll_entry_and_check_withheld(expected_seq, sidx, seq_before, ready_before, tx_bytes, hook_ok);
                if (hook_ok.load(std::memory_order_acquire)) {
                    __atomic_store_n(&h_ctrl->slots[sidx].send_done_seq, prev_seq, __ATOMIC_RELEASE);
                }
            });
        }

        ds41::dspark_body_opt::DsparkW2DirectMrSink sink{};
        sink.ring_ctrl = d_ctrl;
        sink.ring_ds   = d_ds;
        sink.wave_sync = d_ws;
        sink.op        = op;
        sink.flags     = ds41::comm::kRingFlagInlineHint;
        sink.M         = M;

        const bool step_ok = run_m3_with_watchdog(M, sink, "rotation_step");
        if (credit_releaser.joinable()) credit_releaser.join();
        if (!step_ok || !hook_ok.load(std::memory_order_acquire)) return false;

        if (!fx.verify_all_bitwise(M, 128, /*check_final_out=*/false)) return false;
        if (h_ctrl->slots[sidx].gpu_ready_seq != expected_seq ||
            h_ctrl->slots[sidx].op != op ||
            h_ctrl->slots[sidx].elem_count != static_cast<uint64_t>(M) * kH ||
            h_ctrl->gpu_seq_counter != expected_seq) {
            std::fprintf(stderr, "FAIL [%s]: Direct-MR signal mismatch at step=%d\n", label, step);
            return false;
        }
        if (!M3GpuFixture::bytes_equal(fx.ref.d_out, d_tx[sidx], tx_bytes, "direct_mr_tx")) {
            return false;
        }
        uint32_t cta_done = 99u;
        CUDA_CHECK(cudaMemcpy(&cta_done, &d_ws->direct_mr_cta_done, sizeof(cta_done), cudaMemcpyDeviceToHost));
        if (cta_done != 0u) {
            std::fprintf(stderr, "FAIL [%s]: direct_mr_cta_done not self-reset (%u)\n", label, cta_done);
            return false;
        }
    }

    // 2. Deterministic mid-poll failed credit (step 7, M=16 exercises M_TILE=16 Direct-MR!):
    //    wait for poll-entry ack, verify TX canary (all 16 rows), then raise ctrl->fault;
    //    verify TX canary stays 100% intact, fault_cached==1, seq unchanged, cta_done==0.
    {
        const int M_fail            = 16;
        const uint64_t seq_before   = initial_seq + 6ull;
        const uint64_t seq6         = initial_seq + 7ull;
        const uint32_t sidx6        = ds41::comm::ring_slot_index(seq6, initial_seq);
        const uint64_t ready_before = h_ctrl->slots[sidx6].gpu_ready_seq;
        const size_t   tx_bytes     = static_cast<size_t>(M_fail) * kH * sizeof(float);
        std::memset(h_tx[sidx6], 0x5C, tx_bytes);
        __atomic_store_n(h_poll_entered, seq6 ^ 0x5555555555555555ULL, __ATOMIC_RELEASE);

        fx.stage_inputs_async(M_fail, 128, 801, M3GpuFixture::Pattern::Distinct);
        fx.m3.poison_async(fx.stream, 0xA5);
        CUDA_CHECK(cudaStreamSynchronize(fx.stream));

        std::atomic<bool> hook_ok{false};
        std::thread fault_raiser([&, seq6, sidx6, seq_before, ready_before, tx_bytes]() {
            wait_for_poll_entry_and_check_withheld(seq6, sidx6, seq_before, ready_before, tx_bytes, hook_ok);
            __atomic_store_n(&h_ctrl->fault, 1u, __ATOMIC_RELEASE);
        });

        ds41::dspark_body_opt::DsparkW2DirectMrSink sink{};
        sink.ring_ctrl = d_ctrl;
        sink.ring_ds   = d_ds;
        sink.wave_sync = d_ws;
        sink.op        = ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP;
        sink.flags     = ds41::comm::kRingFlagInlineHint;
        sink.M         = M_fail;
        const bool step_ok = run_m3_with_watchdog(M_fail, sink, "failed_credit_m16");
        fault_raiser.join();
        if (!step_ok || !hook_ok.load(std::memory_order_acquire)) return false;

        const uint8_t* tx_u8 = reinterpret_cast<const uint8_t*>(h_tx[sidx6]);
        for (size_t i = 0; i < tx_bytes; ++i) {
            if (tx_u8[i] != 0x5Cu) {
                std::fprintf(stderr, "FAIL [%s]: failed-credit corrupted TX canary at byte %zu\n", label, i);
                return false;
            }
        }
        ds41::comm::GpuRingDevState ds_after{};
        CUDA_CHECK(cudaMemcpy(&ds_after, d_ds, sizeof(ds_after), cudaMemcpyDeviceToHost));
        uint32_t cta_done = 99u;
        CUDA_CHECK(cudaMemcpy(&cta_done, &d_ws->direct_mr_cta_done, sizeof(cta_done), cudaMemcpyDeviceToHost));
        if (ds_after.fault_cached != 1u || ds_after.gpu_seq_counter != seq_before ||
            h_ctrl->gpu_seq_counter != seq_before || h_ctrl->slots[sidx6].gpu_ready_seq != ready_before ||
            cta_done != 0u) {
            std::fprintf(stderr, "FAIL [%s]: failed-credit state mismatch\n", label);
            return false;
        }
    }

    // 3. Pre-granted credit with live ctrl->fault (M=16): exercises last-CTA live fault check
    //    (`ds41_ring_signal_ready_device(..., skip_ctrl_fault_check=false)`) with fresh poison.
    {
        const int M_live            = 16;
        const uint64_t seq_before   = initial_seq + 6ull;
        const uint64_t seq6         = initial_seq + 7ull;
        const uint32_t sidx6        = ds41::comm::ring_slot_index(seq6, initial_seq);
        const uint64_t ready_before = h_ctrl->slots[sidx6].gpu_ready_seq;

        ds41::comm::GpuRingDevState ds_pre{};
        CUDA_CHECK(cudaMemcpy(&ds_pre, d_ds, sizeof(ds_pre), cudaMemcpyDeviceToHost));
        ds_pre.fault_cached           = 0u;
        ds_pre.direct_mr_credit_seq   = seq6;
        ds_pre.direct_mr_credit_claim = seq6;
        CUDA_CHECK(cudaMemcpy(d_ds, &ds_pre, sizeof(ds_pre), cudaMemcpyHostToDevice));
        __atomic_store_n(&h_ctrl->fault, 1u, __ATOMIC_RELEASE);
        CUDA_CHECK(cudaDeviceSynchronize());

        fx.m3.poison_async(fx.stream, 0xA5);
        ds41::dspark_body_opt::DsparkW2DirectMrSink sink{};
        sink.ring_ctrl = d_ctrl;
        sink.ring_ds   = d_ds;
        sink.wave_sync = d_ws;
        sink.op        = ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND;
        sink.flags     = ds41::comm::kRingFlagInlineHint;
        sink.M         = M_live;
        if (!run_m3_with_watchdog(M_live, sink, "pre_granted_live_fault_m16")) return false;

        ds41::comm::GpuRingDevState ds_after{};
        CUDA_CHECK(cudaMemcpy(&ds_after, d_ds, sizeof(ds_after), cudaMemcpyDeviceToHost));
        uint32_t cta_done = 99u;
        CUDA_CHECK(cudaMemcpy(&cta_done, &d_ws->direct_mr_cta_done, sizeof(cta_done), cudaMemcpyDeviceToHost));
        if (ds_after.fault_cached != 1u || ds_after.gpu_seq_counter != seq_before ||
            h_ctrl->gpu_seq_counter != seq_before || h_ctrl->slots[sidx6].gpu_ready_seq != ready_before ||
            cta_done != 0u) {
            std::fprintf(stderr, "FAIL [%s]: pre-granted-credit live-fault check failed\n", label);
            return false;
        }
    }

    // 4. CUDA Graph capture + replay with active Direct-MR sink at M=16 (exercises M_TILE=16 DMR in graph!)
    {
        const int M_g = 16;
        const size_t tx_bytes = static_cast<size_t>(M_g) * kH * sizeof(float);
        __atomic_store_n(&h_ctrl->fault, 0u, __ATOMIC_RELEASE);
        ds41::comm::GpuRingDevState ds_rst{};
        CUDA_CHECK(cudaMemcpy(&ds_rst, d_ds, sizeof(ds_rst), cudaMemcpyDeviceToHost));
        ds_rst.fault_cached = 0u;
        CUDA_CHECK(cudaMemcpy(d_ds, &ds_rst, sizeof(ds_rst), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());

        ds41::dspark_body_opt::DsparkW2DirectMrSink sink{};
        sink.ring_ctrl = d_ctrl;
        sink.ring_ds   = d_ds;
        sink.wave_sync = d_ws;
        sink.op        = ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP;
        sink.flags     = ds41::comm::kRingFlagInlineHint;
        sink.M         = M_g;

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t ge = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(fx.stream, cudaStreamCaptureModeThreadLocal));
        fx.run_m3(M_g, 128, ds41::pack::DTYPE_F32, true, true, true, true, sink);
        CUDA_CHECK(cudaStreamEndCapture(fx.stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&ge, graph, nullptr, nullptr, 0));

        for (int rep = 1; rep <= 2; ++rep) {
            const uint64_t exp_seq = initial_seq + 6ull + static_cast<uint64_t>(rep);
            const uint32_t sidx    = ds41::comm::ring_slot_index(exp_seq, initial_seq);
            const uint64_t prev_seq = exp_seq - ds41::comm::kGpuDirectRingSlots;
            __atomic_store_n(&h_ctrl->slots[sidx].send_done_seq, prev_seq, __ATOMIC_RELEASE);

            fx.stage_inputs_async(M_g, 128, 900 + rep, M3GpuFixture::Pattern::Distinct);
            fx.ref.poison_async(fx.stream, 0x5A);
            fx.run_stock(M_g, 128, ds41::pack::DTYPE_F32);
            fx.m3.poison_async(fx.stream, 0xA5);
            CUDA_CHECK(cudaGraphLaunch(ge, fx.stream));
            CUDA_CHECK(cudaStreamSynchronize(fx.stream));

            if (!fx.verify_all_bitwise(M_g, 128, /*check_final_out=*/false) ||
                h_ctrl->slots[sidx].gpu_ready_seq != exp_seq ||
                h_ctrl->slots[sidx].elem_count != static_cast<uint64_t>(M_g) * kH ||
                !M3GpuFixture::bytes_equal(fx.ref.d_out, d_tx[sidx], tx_bytes, "direct_mr_m16_graph_tx")) {
                std::fprintf(stderr, "FAIL [%s]: Direct-MR M=16 graph replay mismatch rep=%d\n", label, rep);
                cudaGraphExecDestroy(ge);
                cudaGraphDestroy(graph);
                return false;
            }
        }
        CUDA_CHECK(cudaGraphExecDestroy(ge));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    uint64_t* null_ptr = nullptr;
    CUDA_CHECK(cudaMemcpyToSymbol(ds41::comm::ds41_ring_test_poll_entered_ptr, &null_ptr, sizeof(uint64_t*)));
    for (uint32_t s = 0; s < ds41::comm::kGpuDirectRingSlots; ++s) cudaFreeHost(h_tx[s]);
    cudaFree(d_ws);
    cudaFree(d_ds);
    cudaFreeHost(h_poll_entered);
    cudaFreeHost(h_ctrl);
    return true;
}

} // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 1;
    }

    M3GpuFixture fx;
    fx.init();

    // 0. Verify low-level launcher rejects unsupported M=0 and M=17 before any kernel launch!
    for (int bad_m : {0, -1, 17, 32}) {
        const cudaError_t e = fx.launch_m3(bad_m, 128, ds41::pack::DTYPE_F32, true, false, false, false);
        if (e != cudaErrorInvalidValue) {
            std::fprintf(stderr, "FAIL: launch_dspark_moe_m3_pdl accepted bad M=%d (err=%d)\n",
                         bad_m, static_cast<int>(e));
            return 1;
        }
    }

    // 1. Differential parity across raw UE8M0, full DTYPE_SCALE_HYB, AND asymmetric hybrid
    //    combinations (s1=hyb/s3=raw/s2=hyb and s1=raw/s3=hyb/s2=raw), establishing on IDENTICAL
    //    staged inputs that stock-raw == stock-hyb == M3-raw == M3-hyb == M3-asym (0-ULP)!
    const M3GpuFixture::Pattern pats[] = {
        M3GpuFixture::Pattern::Distinct,
        M3GpuFixture::Pattern::AllSharedThree,
        M3GpuFixture::Pattern::NanRepair,
        M3GpuFixture::Pattern::InfScores,
        M3GpuFixture::Pattern::SixWayTie,
    };
    const int e_list[] = {8, 24, 40, 120, 128};
    struct ScaleModeCfg { bool ref_hyb; bool h1; bool h3; bool h2; const char* tag; };
    const ScaleModeCfg mode_cfgs[] = {
        {false, false, false, false, "raw_vs_raw"},
        {false, true,  true,  true,  "stock_raw_vs_m3_hyb"},
        {true,  true,  true,  true,  "stock_hyb_vs_m3_hyb"},
        {false, true,  false, true,  "stock_raw_vs_m3_asym_s1s2"},
        {false, false, true,  false, "stock_raw_vs_m3_asym_s3"},
    };
    for (int M = 1; M <= kMaxM; ++M) {
        const int E_mtp = e_list[(M - 1) % 5];
        const uint32_t bias_dt = (M % 2 == 0) ? ds41::pack::DTYPE_BF16 : ds41::pack::DTYPE_F32;
        for (int pi = 0; pi < 5; ++pi) {
            fx.stage_inputs_async(M, E_mtp, M * 31 + pi * 7, pats[pi]);
            for (const auto& mc : mode_cfgs) {
                fx.ref.poison_async(fx.stream, 0x5A);
                fx.run_stock(M, E_mtp, bias_dt, mc.ref_hyb, mc.ref_hyb, mc.ref_hyb);
                for (int pdl = 0; pdl <= 1; ++pdl) {
                    fx.m3.poison_async(fx.stream, 0xA5);
                    fx.run_m3(M, E_mtp, bias_dt, pdl != 0, mc.h1, mc.h3, mc.h2);
                    CUDA_CHECK(cudaStreamSynchronize(fx.stream));
                    if (!fx.verify_pattern_expectations(M, E_mtp, pats[pi]) ||
                        !fx.verify_all_bitwise(M, E_mtp)) {
                        std::fprintf(stderr, "FAIL: cfg=%s M=%d E=%d bias=%u pat=%d pdl=%d\n",
                                     mc.tag, M, E_mtp, bias_dt, pi, pdl);
                        return 1;
                    }
                }
            }
        }
    }

    // 2. CUDA Graph capture/replay for BOTH M=8 (M_TILE=8) AND M=16 (M_TILE=16) on BOTH raw AND
    //    DTYPE_SCALE_HYB routed scales with FIXED gate weights and changing d_x_bf16 driving
    //    alternating n_active==3 and n_active==M*3.
    for (int M : {8, 16}) {
        for (int hyb = 0; hyb <= 1; ++hyb) {
            fx.use_hybrid_scales = (hyb != 0);
            const int E_mtp = 128;
            fx.stage_fixed_graph_gate_weights(E_mtp);
            CUDA_CHECK(cudaStreamSynchronize(fx.stream));

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(fx.stream, cudaStreamCaptureModeThreadLocal));
            fx.run_m3(M, E_mtp, ds41::pack::DTYPE_BF16, true);
            CUDA_CHECK(cudaStreamEndCapture(fx.stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&ge, graph, nullptr, nullptr, 0));

            const size_t t_elems = static_cast<size_t>(M) * ((kH + 63) / 64);
            std::vector<uint32_t> sentinel(t_elems, 0xA5A55A5Au);

            for (int step = 0; step < 4; ++step) {
                const bool high_active = (step % 2 == 1);
                const int expected_nact = high_active ? (M * 3) : 3;
                fx.stage_graph_x_only_async(M, 500 + step + hyb * 17 + M, high_active);
                fx.ref.poison_async(fx.stream, 0x5A);
                fx.run_stock(M, E_mtp, ds41::pack::DTYPE_BF16);
                CUDA_CHECK(cudaStreamSynchronize(fx.stream));

                CUDA_CHECK(cudaMemcpy(fx.d_ticket, sentinel.data(), t_elems * sizeof(uint32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaDeviceSynchronize());
                fx.m3.poison_async(fx.stream, 0xA5);
                CUDA_CHECK(cudaGraphLaunch(ge, fx.stream));
                CUDA_CHECK(cudaStreamSynchronize(fx.stream));

                int32_t got_nact = -1;
                CUDA_CHECK(cudaMemcpy(&got_nact, fx.m3.d_nact, sizeof(int32_t), cudaMemcpyDeviceToHost));
                if (got_nact != expected_nact) {
                    std::fprintf(stderr, "FAIL: graph replay M=%d hyb=%d step=%d expected n_active=%d got %d\n",
                                 M, hyb, step, expected_nact, got_nact);
                    return 1;
                }
                if (!fx.verify_all_bitwise(M, E_mtp)) {
                    std::fprintf(stderr, "FAIL: CUDA Graph replay mismatch M=%d hyb=%d step=%d\n", M, hyb, step);
                    return 1;
                }
                std::vector<uint32_t> got_ticket(t_elems, 0u);
                CUDA_CHECK(cudaMemcpy(got_ticket.data(), fx.d_ticket, t_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (got_ticket != sentinel) {
                    std::fprintf(stderr, "FAIL: M3 touched stock ticket buffer on graph M=%d hyb=%d step=%d\n", M, hyb, step);
                    return 1;
                }
            }
            CUDA_CHECK(cudaGraphExecDestroy(ge));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
    }

    // 3. Direct-MR 1-Wave protocol on DTYPE_SCALE_HYB scales: zero-based rotation + deterministic
    //    withheld-credit polling + mid-poll fault + pre-granted live fault + UINT64_MAX rollover.
    fx.use_hybrid_scales = true;
    if (!run_direct_mr_suite(fx, 0ull, "hyb_zero_init")) return 1;
    if (!run_direct_mr_suite(fx, UINT64_MAX - 2ull, "hyb_u64_rollover")) return 1;

    std::printf("test_dspark_m3_pdl_gpu: ALL PASSED (expert width %d)\n", kI);
    return 0;
}
