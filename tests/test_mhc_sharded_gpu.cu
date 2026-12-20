// tests/test_mhc_sharded_gpu.cu — GB10 verification + 40-layer cold-L2 kill-test
// for DS41_MHC_SHARDED (3-group quarter-sharded Attention + FFN mHC, 288 B/row/rank)
// and DS41_GRAPH_NODE_PRIO (cudaGraphInstantiateFlagUseNodePriority).
//
// Gate 1: 4 x 30-CTA shards + 1-CTA Sinkhorn == production split40<1,true,true>
//         across M = 1, 2, 4, 6, 8 x 80 cold FP32 matrices (0 bit diffs, grp_ctr == 0).
// Gate 2: Concurrent 56-CTA QKV Direct-MR + 30-CTA mHC shard sharing
//         wave_sync->qkv_direct_mr_cta_done (86 CTAs) over a 4-rank fake ring
//         with slot rotation and seq wrap past UINT64_MAX (0 bit diffs, QKV TX intact).
// Gate 3: 40-layer cold-L2 decode CUDA graph comparing Phase A (UseNodePriority)
//         and Phase B (Attn-only, FFN-only, Full Attn+FFN sharded + UseNodePriority)
//         against stock v0.8.0 (DS41_MHC_SIDE_STREAM=1, 157.3 MB).
#include "mhc_gpu_fixture.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_mhc_sharded.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace ds41::runtime {
namespace {
#include "ds41_mhc_sharded.cuh"

constexpr int kLayers = kNumLayers;          // 40
constexpr int kSub    = 2 * kNumLayers;      // 80
constexpr int kWidth  = 4 * kHiddenSize;     // 20480
constexpr int kWsize  = kWidth * 24;         // floats per hc_fn (1.966 MB)

template <class T> struct Buf {
    T* p = nullptr;
    explicit Buf(size_t n) {
        CHECK_CUDA(cudaMalloc(&p, n * sizeof(T)));
        CHECK_CUDA(cudaMemset(p, 0, n * sizeof(T)));
    }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
};

__global__ void stream_bw_kernel(const uint4* __restrict__ p, size_t n_u4, float* __restrict__ sink) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        const uint4 v = dev_ld_u4_pol(p + i, dev_evict_first_pol());
        acc ^= v.x + v.y + v.z + v.w;
    }
    if (acc == 0x9e3779b9u) sink[blockIdx.x] = 1.0f;
}

__global__ void hold_ns_kernel(unsigned long long ns) {
    unsigned long long t0 = 0ull, now = 0ull;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now < t0 + ns);
}

__global__ void l2pf_sim_kernel(const uint8_t* __restrict__ p, size_t bytes, unsigned long long pace_ns) {
    const int tid = static_cast<int>(threadIdx.x);
    for (size_t off = static_cast<size_t>(tid) * 128u; off < bytes; off += 32u * 128u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("prefetch.global.L2::evict_normal [%0];" :: "l"(p + off));
#endif
        if (pace_ns > 0ull && tid == 0) {
            unsigned long long t0 = 0ull, now = 0ull;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
            do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); } while (now < t0 + pace_ns);
        }
    }
}

__global__ void copy_outputs_kernel(const float* pre, const float* post, const float* comb, int m, float* out) {
    for (int i = threadIdx.x; i < m * 24; i += blockDim.x) {
        const int r = i / 24, j = i % 24;
        out[i] = (j < 4) ? pre[r * 4 + j] : ((j < 8) ? post[r * 4 + j - 4] : comb[r * 16 + j - 8]);
    }
}

bool compare_bits(const std::vector<float>& a, const std::vector<float>& b, const char* tag) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "FAIL %s: size mismatch %zu vs %zu\n", tag, a.size(), b.size());
        return false;
    }
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0u, ub = 0u;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            if (diffs < 4) {
                std::fprintf(stderr, "FAIL %s idx=%zu ref=%08x (%.8g) got=%08x (%.8g)\n",
                             tag, i, ua, a[i], ub, b[i]);
            }
            ++diffs;
        }
    }
    if (diffs > 0) {
        std::fprintf(stderr, "FAIL %s: %zu bit diffs\n", tag, diffs);
        return false;
    }
    return true;
}

void verify_ctr_zero(const uint32_t* d_ctr, int n, const char* tag) {
    std::vector<uint32_t> h(static_cast<size_t>(n), 1u);
    CHECK_CUDA(cudaMemcpy(h.data(), d_ctr, h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        if (h[i] != 0u) {
            std::fprintf(stderr, "FAIL %s: ctr[%d] = %u != 0\n", tag, i, h[i]);
            std::exit(1);
        }
    }
}

void run_gate1_bit_exact(const Buf<__nv_bfloat16>& d_h4, const Buf<float>& d_bank,
                         const Buf<float>& d_rsqrt, const Buf<float>& d_scale, const Buf<float>& d_bias) {
    namespace sh = ds41::mhc_sharded;
    Buf<float> d_split(mhc_behind_ar::kMhcSplitScratchElems);
    Buf<uint32_t> d_arrive(32);
    Buf<uint32_t> d_grp_ctr(32);
    Buf<float> d_rx(4u * sh::kMaxRows * sh::kPayloadFloatsPerRow);
    Buf<float> d_pre_ref(sh::kMaxRows * 4), d_post_ref(sh::kMaxRows * 4), d_comb_ref(sh::kMaxRows * 16);
    Buf<float> d_pre_got(sh::kMaxRows * 4), d_post_got(sh::kMaxRows * 4), d_comb_got(sh::kMaxRows * 16);

    const int ms[] = {1, 2, 4, 6, 8};
    for (int m : ms) {
        for (int s = 0; s < kSub; ++s) {
            const float* wl = d_bank.p + static_cast<size_t>(s) * kWsize;
            rt_mhc_project_hilo_tc_split40_kernel<1, true, true><<<dim3(3, 1, 40), 128>>>(
                d_h4.p, wl, d_split.p, m, kHiddenSize, d_arrive.p, d_rsqrt.p,
                d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
                d_pre_ref.p, d_post_ref.p, d_comb_ref.p);
            for (int r = 0; r < 4; ++r) {
                float* self_slice = d_rx.p + static_cast<size_t>(r) * m * sh::kPayloadFloatsPerRow;
                rt_mhc_shard_split30_buf_kernel<<<dim3(sh::kShardGridX, 1, sh::kShardGridZ), 128>>>(
                    d_h4.p, wl, d_split.p, d_grp_ctr.p, self_slice, m, kHiddenSize, r);
            }
            rt_mhc_shard_buf_sinkhorn_kernel<<<1, 128>>>(
                d_rx.p, m, d_rsqrt.p,
                d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
                d_pre_got.p, d_post_got.p, d_comb_got.p);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> ref(m * 24), got(m * 24);
            CHECK_CUDA(cudaMemcpy(ref.data(), d_pre_ref.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ref.data() + m * 4, d_post_ref.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ref.data() + m * 8, d_comb_ref.p, m * 16 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data(), d_pre_got.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data() + m * 4, d_post_got.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data() + m * 8, d_comb_got.p, m * 16 * sizeof(float), cudaMemcpyDeviceToHost));
            if (!compare_bits(ref, got, "gate1_split30_vs_split40")) std::exit(1);
        }
        verify_ctr_zero(d_arrive.p, 1, "gate1_arrive");
        verify_ctr_zero(d_grp_ctr.p, sh::kGroupCtrs, "gate1_grp_ctr");
    }
    std::printf("PASS Gate 1: 4 x 30-CTA shards (288 B/row/rank) + 1-CTA Sinkhorn == split40, 0 bit diffs (M=1,2,4,6,8 x 80 cold matrices)\n");
}

void run_gate2_dmr_transport(const Buf<__nv_bfloat16>& d_h4, const Buf<float>& d_bank,
                             const Buf<float>& d_rsqrt, const Buf<float>& d_scale, const Buf<float>& d_bias) {
    namespace sh = ds41::mhc_sharded;
    constexpr int qr_local = kQLoraRank / 4; // 320
    constexpr int kv_local = kHeadDim / 4;   // 128
    constexpr int qkv_row_u16 = qr_local + kv_local; // 448
    constexpr size_t kSlotBytes = 16384u;

    Buf<uint8_t> d_act_fp8(sh::kMaxRows * kHiddenSize), d_act_sc(sh::kMaxRows * (kHiddenSize / 32));
    Buf<uint8_t> d_wqa(kQLoraRank * kHiddenSize), d_sqa(kQLoraRank * (kHiddenSize / 32));
    Buf<uint8_t> d_wkv(kHeadDim * kHiddenSize), d_skv(kHeadDim * (kHiddenSize / 32));
    Buf<__nv_bfloat16> d_qkv_dummy(sh::kMaxRows * qkv_row_u16);
    {
        std::mt19937 rng(42);
        std::vector<uint8_t> tmp(kQLoraRank * kHiddenSize);
        for (auto& b : tmp) b = static_cast<uint8_t>((rng() % 29) + 1);
        CHECK_CUDA(cudaMemcpy(d_wqa.p, tmp.data(), tmp.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wkv.p, tmp.data(), kHeadDim * kHiddenSize, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_act_fp8.p, tmp.data(), sh::kMaxRows * kHiddenSize, cudaMemcpyHostToDevice));
        std::fill(tmp.begin(), tmp.begin() + kQLoraRank * (kHiddenSize / 32), 127u);
        CHECK_CUDA(cudaMemcpy(d_sqa.p, tmp.data(), kQLoraRank * (kHiddenSize / 32), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_skv.p, tmp.data(), kHeadDim * (kHiddenSize / 32), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_act_sc.p, tmp.data(), sh::kMaxRows * (kHiddenSize / 32), cudaMemcpyHostToDevice));
    }

    Buf<ds41::comm::GpuDirectRingControl> d_ctrl[4] = {Buf<ds41::comm::GpuDirectRingControl>(1),
        Buf<ds41::comm::GpuDirectRingControl>(1), Buf<ds41::comm::GpuDirectRingControl>(1),
        Buf<ds41::comm::GpuDirectRingControl>(1)};
    Buf<ds41::comm::GpuRingDevState> d_ds[4] = {Buf<ds41::comm::GpuRingDevState>(1),
        Buf<ds41::comm::GpuRingDevState>(1), Buf<ds41::comm::GpuRingDevState>(1),
        Buf<ds41::comm::GpuRingDevState>(1)};
    Buf<ds41::wormhole::WormholeSharedWaveSync> d_ws[4] = {Buf<ds41::wormhole::WormholeSharedWaveSync>(1),
        Buf<ds41::wormhole::WormholeSharedWaveSync>(1), Buf<ds41::wormhole::WormholeSharedWaveSync>(1),
        Buf<ds41::wormhole::WormholeSharedWaveSync>(1)};
    Buf<uint8_t> d_slab(4u * 3u * 4u * kSlotBytes); // 4 ranks x 3 slots x (1 TX + 3 RX)
    Buf<uint64_t> d_seq_out(4);
    Buf<float> d_split(mhc_behind_ar::kMhcSplitScratchElems);
    Buf<uint32_t> d_arrive(32), d_grp_ctr(32);
    Buf<float> d_pre_ref(sh::kMaxRows * 4), d_post_ref(sh::kMaxRows * 4), d_comb_ref(sh::kMaxRows * 16);
    Buf<float> d_pre_got(sh::kMaxRows * 4), d_post_got(sh::kMaxRows * 4), d_comb_got(sh::kMaxRows * 16);

    cudaStream_t s_main{}, s_mhc{};
    cudaEvent_t ev_fork{}, ev_tx{};
    CHECK_CUDA(cudaStreamCreateWithFlags(&s_main, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreateWithFlags(&s_mhc, cudaStreamNonBlocking));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_tx, cudaEventDisableTiming));

    // Exercise 6 steps across 3 rotating ring slots (slot indices 1, 2, 0, 1, 2, 0).
    const uint64_t init_seq = 100ull;
    uint8_t* tx_ptr[4][3]{};
    uint8_t* rx_ptr[4][3][3]{};
    for (int r = 0; r < 4; ++r) {
        ds41::comm::GpuDirectRingControl h_ctrl{};
        ds41::comm::GpuRingDevState h_ds{};
        h_ctrl.self_rank = static_cast<uint32_t>(r);
        h_ctrl.world_size = 4u;
        h_ctrl.num_slots = 3u;
        h_ctrl.direct_mr_enabled = 1u;
        h_ctrl.initial_seq = init_seq;
        h_ctrl.gpu_seq_counter = init_seq;
        h_ds.self_rank = static_cast<uint32_t>(r);
        h_ds.initial_seq = init_seq;
        h_ds.gpu_seq_counter = init_seq;
        h_ds.direct_mr_enabled = 1u;
        h_ds.rx_capacity_bytes = kSlotBytes;
        h_ds.direct_mr_credit_seq = init_seq;
        h_ds.direct_mr_credit_claim = init_seq;
        for (int sl = 0; sl < 3; ++sl) {
            const size_t base = (static_cast<size_t>(r) * 3u + sl) * 4u * kSlotBytes;
            tx_ptr[r][sl] = d_slab.p + base;
            h_ctrl.slots[sl].dev_tx_buf = tx_ptr[r][sl];
            h_ctrl.slots[sl].tx_capacity_bytes = kSlotBytes;
            h_ctrl.slots[sl].rx_capacity_bytes = kSlotBytes;
            h_ctrl.slots[sl].send_done_seq = init_seq;
            h_ds.tx_buf[sl] = tx_ptr[r][sl];
            for (int p = 0; p < 3; ++p) {
                rx_ptr[r][sl][p] = d_slab.p + base + (1u + p) * kSlotBytes;
                h_ctrl.slots[sl].dev_rx_buf[p] = rx_ptr[r][sl][p];
                h_ds.rx_buf[sl][p] = rx_ptr[r][sl][p];
            }
        }
        CHECK_CUDA(cudaMemcpy(d_ctrl[r].p, &h_ctrl, sizeof(h_ctrl), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ds[r].p, &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice));
    }

    const int step_ms[6] = {1, 2, 4, 6, 8, 2};
    for (int step = 0; step < 6; ++step) {
        const int m = step_ms[step];
        const float* wl = d_bank.p + static_cast<size_t>(step) * kWsize;
        const size_t qkv_elems = static_cast<size_t>(m) * qkv_row_u16;
        const size_t total_elems = qkv_elems + static_cast<size_t>(m) * sh::kPayloadU16PerRow;
        const size_t byte_off = mhc_shard_payload_byte_off(m, qkv_row_u16);
        const uint64_t expected_seq = init_seq + static_cast<uint64_t>(step + 1);
        const uint32_t sidx = ds41::comm::ring_slot_index(expected_seq, init_seq);

        // Reference unsharded mHC
        rt_mhc_project_hilo_tc_split40_kernel<1, true, true><<<dim3(3, 1, 40), 128, 0, s_main>>>(
            d_h4.p, wl, d_split.p, m, kHiddenSize, d_arrive.p, d_rsqrt.p,
            d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
            d_pre_ref.p, d_post_ref.p, d_comb_ref.p);
        CHECK_CUDA(cudaStreamSynchronize(s_main));
        std::vector<float> ref(m * 24);
        CHECK_CUDA(cudaMemcpy(ref.data(), d_pre_ref.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref.data() + m * 4, d_post_ref.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref.data() + m * 8, d_comb_ref.p, m * 16 * sizeof(float), cudaMemcpyDeviceToHost));

        // Run all 4 ranks' concurrent QKV (56 CTAs) + mHC shard (30 CTAs) -> 86-CTA shared wave sync!
        for (int r = 0; r < 4; ++r) {
            // Baseline stock QKV TX for byte-for-byte comparison
            Buf<__nv_bfloat16> d_qkv_ref(qkv_elems);
            CHECK_CUDA(ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
                d_act_fp8.p, d_act_sc.p, d_wqa.p, d_sqa.p, d_wkv.p, d_skv.p,
                d_qkv_ref.p, m, qr_local, kv_local, kHiddenSize, r * qr_local, r * kv_local, s_main));
            CHECK_CUDA(cudaStreamSynchronize(s_main));

            ds41::decode_fused::QkvDirectMrSink sink{};
            sink.ring_ctrl           = d_ctrl[r].p;
            sink.ring_ds             = d_ds[r].p;
            sink.wave_sync           = d_ws[r].p;
            sink.flags               = 0u;
            sink.extra_ctas          = static_cast<uint32_t>(sh::kShardCtas);
            sink.elem_count_override = static_cast<uint64_t>(total_elems);
            sink.seq_out             = d_seq_out.p + r;

            CHECK_CUDA(cudaEventRecord(ev_fork, s_main));
            CHECK_CUDA(cudaStreamWaitEvent(s_mhc, ev_fork, 0));
            rt_mhc_shard_split30_dmr_kernel<<<dim3(sh::kShardGridX, 1, sh::kShardGridZ), 128, 0, s_mhc>>>(
                d_h4.p, wl, d_split.p, d_grp_ctr.p, m, kHiddenSize, r,
                d_ctrl[r].p, d_ds[r].p, d_ws[r].p, byte_off,
                56u + static_cast<uint32_t>(sh::kShardCtas), static_cast<uint64_t>(total_elems), 0u,
                d_seq_out.p + r);
            CHECK_CUDA(cudaEventRecord(ev_tx, s_mhc));
            CHECK_CUDA(ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
                d_act_fp8.p, d_act_sc.p, d_wqa.p, d_sqa.p, d_wkv.p, d_skv.p,
                d_qkv_dummy.p, m, qr_local, kv_local, kHiddenSize, r * qr_local, r * kv_local,
                s_main, -1, sink));
            CHECK_CUDA(cudaStreamWaitEvent(s_main, ev_tx, 0));
            CHECK_CUDA(cudaStreamSynchronize(s_main));

            // Verify published seq, elem_count, wave_sync reset, grp_ctr reset, and QKV TX parity!
            uint64_t got_seq = 0ull;
            CHECK_CUDA(cudaMemcpy(&got_seq, d_seq_out.p + r, sizeof(got_seq), cudaMemcpyDeviceToHost));
            ds41::comm::GpuDirectRingControl h_ctrl{};
            CHECK_CUDA(cudaMemcpy(&h_ctrl, d_ctrl[r].p, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
            if (got_seq != expected_seq || h_ctrl.slots[sidx].elem_count != total_elems) {
                std::fprintf(stderr, "FAIL gate2 step=%d rank=%d seq=%llu!=%llu elems=%llu!=%zu\n",
                             step, r, (unsigned long long)got_seq, (unsigned long long)expected_seq,
                             (unsigned long long)h_ctrl.slots[sidx].elem_count, total_elems);
                std::exit(1);
            }
            // Advance fake proxy credit so slot rotation works
            h_ctrl.slots[sidx].send_done_seq = expected_seq;
            CHECK_CUDA(cudaMemcpy(d_ctrl[r].p, &h_ctrl, sizeof(h_ctrl), cudaMemcpyHostToDevice));

            ds41::wormhole::WormholeSharedWaveSync h_ws{};
            CHECK_CUDA(cudaMemcpy(&h_ws, d_ws[r].p, sizeof(h_ws), cudaMemcpyDeviceToHost));
            if (h_ws.qkv_direct_mr_cta_done != 0u) {
                std::fprintf(stderr, "FAIL gate2 wave_sync leaked %u\n", h_ws.qkv_direct_mr_cta_done);
                std::exit(1);
            }
            verify_ctr_zero(d_grp_ctr.p, sh::kGroupCtrs, "gate2_grp_ctr");

            std::vector<uint8_t> h_qkv_ref(qkv_elems * 2), h_qkv_tx(qkv_elems * 2);
            CHECK_CUDA(cudaMemcpy(h_qkv_ref.data(), d_qkv_ref.p, h_qkv_ref.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_qkv_tx.data(), tx_ptr[r][sidx], h_qkv_tx.size(), cudaMemcpyDeviceToHost));
            if (std::memcmp(h_qkv_ref.data(), h_qkv_tx.data(), h_qkv_ref.size()) != 0) {
                std::fprintf(stderr, "FAIL gate2 step=%d rank=%d QKV TX bytes corrupted!\n", step, r);
                std::exit(1);
            }
        }

        // Simulate RDMA 1-hop exchange: copy each peer's TX into every rank's RX
        const size_t xfer_bytes = total_elems * sizeof(uint16_t);
        for (int dst_r = 0; dst_r < 4; ++dst_r) {
            for (int p = 0; p < 3; ++p) {
                const int src_r = ds41::comm::ring_peer_rank(dst_r, p);
                CHECK_CUDA(cudaMemcpy(rx_ptr[dst_r][sidx][p], tx_ptr[src_r][sidx], xfer_bytes, cudaMemcpyDeviceToDevice));
            }
        }

        // Verify 1-CTA RX+Sinkhorn on every rank matches reference with 0 bit diffs!
        for (int r = 0; r < 4; ++r) {
            rt_mhc_shard_dmr_rx_sinkhorn_kernel<<<1, 128, 0, s_mhc>>>(
                d_ds[r].p, d_seq_out.p + r, byte_off, m, d_rsqrt.p,
                d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
                d_pre_got.p, d_post_got.p, d_comb_got.p);
            CHECK_CUDA(cudaStreamSynchronize(s_mhc));
            std::vector<float> got(m * 24);
            CHECK_CUDA(cudaMemcpy(got.data(), d_pre_got.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data() + m * 4, d_post_got.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data() + m * 8, d_comb_got.p, m * 16 * sizeof(float), cudaMemcpyDeviceToHost));
            if (!compare_bits(ref, got, "gate2_dmr_rx_sinkhorn")) std::exit(1);
        }
    }

    CHECK_CUDA(cudaEventDestroy(ev_fork));
    CHECK_CUDA(cudaEventDestroy(ev_tx));
    CHECK_CUDA(cudaStreamDestroy(s_main));
    CHECK_CUDA(cudaStreamDestroy(s_mhc));
    std::printf("PASS Gate 2: Direct-MR 86-CTA wave sync (56 QKV + 30 mHC) + 1-CTA RX Sinkhorn, 6 rotating steps, 0 bit diffs\n");
}

enum class Arm {
    V080Base,
    PhaseAPrioLo,
    PhaseBAttnOnly,
    PhaseBFfnOnly,
    PhaseBFullNoPrio,
    PhaseBFull,
    OracleNoMhc
};
const char* arm_name(Arm a) {
    switch (a) {
        case Arm::V080Base:         return "v080_base         ";
        case Arm::PhaseAPrioLo:     return "phaseA_prio_lo    ";
        case Arm::PhaseBAttnOnly:   return "phaseB_attn_only  ";
        case Arm::PhaseBFfnOnly:    return "phaseB_ffn_only   ";
        case Arm::PhaseBFullNoPrio: return "phaseB_full_noprio";
        case Arm::PhaseBFull:       return "phaseB_full       ";
        case Arm::OracleNoMhc:      return "oracle_no_mhc     ";
    }
    return "?";
}

void run_gate3_40l_benchmark(const Buf<__nv_bfloat16>& d_h4, const Buf<float>& d_bank,
                             const Buf<float>& d_rsqrt, const Buf<float>& d_scale, const Buf<float>& d_bias) {
    namespace sh = ds41::mhc_sharded;
    int least_prio = 0, greatest_prio = 0;
    CHECK_CUDA(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    const int mid_prio = (least_prio + greatest_prio) / 2;

    // 512 MiB cold DRAM pool for realistic GEMV streaming
    constexpr size_t kPoolBytes = 512ull << 20;
    Buf<uint4> d_pool(kPoolBytes / sizeof(uint4));
    Buf<float> d_sink(512);
    Buf<float> d_split(mhc_behind_ar::kMhcSplitScratchElems);
    Buf<uint32_t> d_arrive(32), d_grp_ctr(32);
    // Per-sublayer 4-rank RX bank so ranks 1..3 hold exact precomputed shard partials
    // while rank 0 computes live inside the 40-layer graph -> exact 0-ULP Gate 3 verification!
    const size_t sub_rx_stride = 4u * sh::kMaxRows * sh::kPayloadFloatsPerRow;
    Buf<float> d_rx_bank(static_cast<size_t>(kSub) * sub_rx_stride);
    Buf<float> d_pre(sh::kMaxRows * 4), d_post(sh::kMaxRows * 4), d_comb(sh::kMaxRows * 16);
    Buf<float> d_out(static_cast<size_t>(kSub) * sh::kMaxRows * 24);

    auto prep_peer_shards = [&](int m) {
        const size_t q_floats = static_cast<size_t>(m) * sh::kPayloadFloatsPerRow;
        for (int sub = 0; sub < kSub; ++sub) {
            const float* w = d_bank.p + static_cast<size_t>(sub) * kWsize;
            float* rx_sub = d_rx_bank.p + static_cast<size_t>(sub) * sub_rx_stride;
            for (int r = 1; r < 4; ++r) {
                rt_mhc_shard_split30_buf_kernel<<<dim3(sh::kShardGridX, 1, sh::kShardGridZ), 128>>>(
                    d_h4.p, w, d_split.p, d_grp_ctr.p, rx_sub + static_cast<size_t>(r) * q_floats,
                    m, kHiddenSize, r);
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());
    };

    auto measure_arm = [&](Arm arm, int m, unsigned long long ar_wait_ns, unsigned long long w1w3_ns,
                           std::vector<float>* out_dump) -> float {
        const bool use_node_prio = (arm != Arm::V080Base && arm != Arm::PhaseBFullNoPrio);
        const bool mhc_low = (arm == Arm::PhaseAPrioLo);
        const bool aux_low = (arm == Arm::PhaseAPrioLo || arm == Arm::PhaseBFull);
        const bool shard_attn = (arm == Arm::PhaseBAttnOnly || arm == Arm::PhaseBFullNoPrio || arm == Arm::PhaseBFull);
        const bool shard_ffn  = (arm == Arm::PhaseBFfnOnly  || arm == Arm::PhaseBFullNoPrio || arm == Arm::PhaseBFull);
        const auto sp = mhc_behind_ar::resolve_stream_priorities(least_prio, greatest_prio, use_node_prio, mhc_low, aux_low);

        cudaStream_t s_main{}, s_mhc{}, s_aux{};
        cudaEvent_t ev_fork{}, ev_tx{}, ev_ja{}, ev_jf{}, ev_aux{}, ev_b{}, ev_e{};
        if (use_node_prio) CHECK_CUDA(cudaStreamCreateWithPriority(&s_main, cudaStreamDefault, sp.main_prio));
        else               CHECK_CUDA(cudaStreamCreate(&s_main));
        CHECK_CUDA(cudaStreamCreateWithPriority(&s_mhc, cudaStreamNonBlocking, sp.mhc_prio));
        CHECK_CUDA(cudaStreamCreateWithPriority(&s_aux, cudaStreamNonBlocking, sp.aux_prio));
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_tx, cudaEventDisableTiming));
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_ja, cudaEventDisableTiming));
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_jf, cudaEventDisableTiming));
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_aux, cudaEventDisableTiming));
        CHECK_CUDA(cudaEventCreate(&ev_b));
        CHECK_CUDA(cudaEventCreate(&ev_e));

        const size_t pool_u4 = kPoolBytes / sizeof(uint4);
        size_t off = 0;
        auto run_bw = [&](int ctas, size_t bytes) {
            const size_t n = bytes / sizeof(uint4);
            if (off + n > pool_u4) off = 0;
            stream_bw_kernel<<<ctas, 128, 0, s_main>>>(d_pool.p + off, n, d_sink.p);
            off += n;
        };

        cudaGraph_t g{};
        CHECK_CUDA(cudaStreamBeginCapture(s_main, cudaStreamCaptureModeThreadLocal));
        for (int L = 0; L < kLayers; ++L) {
            const float* w_attn = d_bank.p + static_cast<size_t>(2 * L + 0) * kWsize;
            const float* w_ffn  = d_bank.p + static_cast<size_t>(2 * L + 1) * kWsize;
            float* rx_attn = d_rx_bank.p + static_cast<size_t>(2 * L + 0) * sub_rx_stride;
            float* rx_ffn  = d_rx_bank.p + static_cast<size_t>(2 * L + 1) * sub_rx_stride;

            // --- ATTENTION SUBLAYER ---
            if (arm != Arm::OracleNoMhc && shard_attn) {
                CHECK_CUDA(cudaEventRecord(ev_fork, s_main));
                CHECK_CUDA(cudaStreamWaitEvent(s_mhc, ev_fork, 0));
                rt_mhc_shard_split30_buf_kernel<<<dim3(sh::kShardGridX, 1, sh::kShardGridZ), 128, 0, s_mhc>>>(
                    d_h4.p, w_attn, d_split.p, d_grp_ctr.p, rx_attn, m, kHiddenSize, 0);
                CHECK_CUDA(cudaEventRecord(ev_tx, s_mhc));
            }
            // Q_A + KV (56 CTAs, 2.29 MB)
            run_bw(56, 2359296u);
            if (arm != Arm::OracleNoMhc && shard_attn) {
                CHECK_CUDA(cudaStreamWaitEvent(s_main, ev_tx, 0));
            }
            // q_ag wire wait (6 us)
            hold_ns_kernel<<<1, 32, 0, s_main>>>(6000ull);
            if (arm != Arm::OracleNoMhc && shard_attn) {
                CHECK_CUDA(cudaEventRecord(ev_fork, s_main));
                CHECK_CUDA(cudaStreamWaitEvent(s_mhc, ev_fork, 0));
                rt_mhc_shard_buf_sinkhorn_kernel<<<1, 128, 0, s_mhc>>>(
                    rx_attn, m, d_rsqrt.p, d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
                    d_pre.p, d_post.p, d_comb.p);
                CHECK_CUDA(cudaEventRecord(ev_ja, s_mhc));
            }
            // q_norms + wq_b (10.49 MB)
            run_bw(256, 10485760u);
            // Attention core (~20 us / 4.8 MB DRAM flash+indexer) + 2 MiB W3 L2PF on s_aux_ + unsharded attn mHC (if !shard_attn)
            CHECK_CUDA(cudaEventRecord(ev_aux, s_main));
            CHECK_CUDA(cudaStreamWaitEvent(s_aux, ev_aux, 0));
            l2pf_sim_kernel<<<1, 32, 0, s_aux>>>(reinterpret_cast<const uint8_t*>(d_pool.p), 2u << 20, 128ull);
            if (arm != Arm::OracleNoMhc && !shard_attn) {
                CHECK_CUDA(cudaEventRecord(ev_fork, s_main));
                CHECK_CUDA(cudaStreamWaitEvent(s_mhc, ev_fork, 0));
                rt_mhc_project_hilo_tc_split40_kernel<1, true, true><<<dim3(3, 1, 40), 128, 0, s_mhc>>>(
                    d_h4.p, w_attn, d_split.p, m, kHiddenSize, d_arrive.p, d_rsqrt.p,
                    d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
                    d_pre.p, d_post.p, d_comb.p);
                CHECK_CUDA(cudaEventRecord(ev_ja, s_mhc));
            }
            run_bw(64, 4800000u);
            // wo_a + wo_b (17.45 MB)
            run_bw(192, 17450000u);
            // Attn AR wait + mHC join
            if (arm != Arm::OracleNoMhc) CHECK_CUDA(cudaStreamWaitEvent(s_main, ev_ja, 0));
            hold_ns_kernel<<<1, 32, 0, s_main>>>(ar_wait_ns);
            copy_outputs_kernel<<<1, 128, 0, s_main>>>(d_pre.p, d_post.p, d_comb.p, m,
                                                       d_out.p + static_cast<size_t>(2 * L + 0) * sh::kMaxRows * 24);

            // --- FFN SUBLAYER ---
            if (arm != Arm::OracleNoMhc && !shard_ffn) {
                // v0.8.0 forks 120-CTA full FFN mHC right at FFN entry (colliding with router_shared!)
                CHECK_CUDA(cudaEventRecord(ev_fork, s_main));
                CHECK_CUDA(cudaStreamWaitEvent(s_mhc, ev_fork, 0));
                rt_mhc_project_hilo_tc_split40_kernel<1, true, true><<<dim3(3, 1, 40), 128, 0, s_mhc>>>(
                    d_h4.p, w_ffn, d_split.p, m, kHiddenSize, d_arrive.p, d_rsqrt.p,
                    d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
                    d_pre.p, d_post.p, d_comb.p);
                CHECK_CUDA(cudaEventRecord(ev_jf, s_mhc));
            }
            // router_shared (192 CTAs = 4.0x48 SMs, 10.0 MB DRAM)
            run_bw(192, 10014720u);
            if (arm != Arm::OracleNoMhc && shard_ffn) {
                // Sharded FFN forks AFTER router_shared (at W1W3 entry): 30 CTAs + 10 us 1-CTA RDMA AG + 1-CTA Sinkhorn
                CHECK_CUDA(cudaEventRecord(ev_fork, s_main));
                CHECK_CUDA(cudaStreamWaitEvent(s_mhc, ev_fork, 0));
                rt_mhc_shard_split30_buf_kernel<<<dim3(sh::kShardGridX, 1, sh::kShardGridZ), 128, 0, s_mhc>>>(
                    d_h4.p, w_ffn, d_split.p, d_grp_ctr.p, rx_ffn, m, kHiddenSize, 0);
                hold_ns_kernel<<<1, 32, 0, s_mhc>>>(10000ull); // 1-CTA 288*M B RDMA AG
                rt_mhc_shard_buf_sinkhorn_kernel<<<1, 128, 0, s_mhc>>>(
                    rx_ffn, m, d_rsqrt.p, d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
                    d_pre.p, d_post.p, d_comb.p);
                CHECK_CUDA(cudaEventRecord(ev_jf, s_mhc));
            }
            // Routed MoE W1W3 (~22 MB/L = 100 us at M=2, ~33 MB/L = 150 us at M=4, ~40 MB/L = 180 us at M=6)
            // Note: 220 GB/s = 220 B/ns -> w1w3_ns * 220 bytes (not /1000).
            const size_t moe_leg_bytes = static_cast<size_t>(w1w3_ns) * 220ull;
            run_bw(96, moe_leg_bytes);
            if (arm != Arm::OracleNoMhc && shard_ffn) {
                // Pre-W2 join inside finish_shared()
                CHECK_CUDA(cudaStreamWaitEvent(s_main, ev_jf, 0));
            }
            // Routed MoE W2
            run_bw(96, moe_leg_bytes);
            // MoE AR wait + join
            if (arm != Arm::OracleNoMhc && !shard_ffn) CHECK_CUDA(cudaStreamWaitEvent(s_main, ev_jf, 0));
            hold_ns_kernel<<<1, 32, 0, s_main>>>(ar_wait_ns);
            copy_outputs_kernel<<<1, 128, 0, s_main>>>(d_pre.p, d_post.p, d_comb.p, m,
                                                       d_out.p + static_cast<size_t>(2 * L + 1) * sh::kMaxRows * 24);
        }
        // Join s_aux_ before graph end so capture has single sink
        CHECK_CUDA(cudaEventRecord(ev_aux, s_aux));
        CHECK_CUDA(cudaStreamWaitEvent(s_main, ev_aux, 0));

        CHECK_CUDA(cudaStreamEndCapture(s_main, &g));
        cudaGraphExec_t exec{};
        const unsigned long long flags = use_node_prio
            ? static_cast<unsigned long long>(cudaGraphInstantiateFlagUseNodePriority) : 0ull;
        CHECK_CUDA(cudaGraphInstantiate(&exec, g, flags));
        CHECK_CUDA(cudaGraphDestroy(g));

        // Warmup (2 replays) + 11 timed replays (median)
        CHECK_CUDA(cudaGraphLaunch(exec, s_main));
        CHECK_CUDA(cudaGraphLaunch(exec, s_main));
        CHECK_CUDA(cudaStreamSynchronize(s_main));
        std::vector<float> times(11);
        for (float& ms : times) {
            CHECK_CUDA(cudaEventRecord(ev_b, s_main));
            CHECK_CUDA(cudaGraphLaunch(exec, s_main));
            CHECK_CUDA(cudaEventRecord(ev_e, s_main));
            CHECK_CUDA(cudaEventSynchronize(ev_e));
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev_b, ev_e));
        }
        std::sort(times.begin(), times.end());
        const float med = times[times.size() / 2];

        if (out_dump != nullptr) {
            out_dump->resize(static_cast<size_t>(kSub) * sh::kMaxRows * 24);
            CHECK_CUDA(cudaMemcpy(out_dump->data(), d_out.p, out_dump->size() * sizeof(float), cudaMemcpyDeviceToHost));
        }

        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaEventDestroy(ev_fork));
        CHECK_CUDA(cudaEventDestroy(ev_tx));
        CHECK_CUDA(cudaEventDestroy(ev_ja));
        CHECK_CUDA(cudaEventDestroy(ev_jf));
        CHECK_CUDA(cudaEventDestroy(ev_aux));
        CHECK_CUDA(cudaEventDestroy(ev_b));
        CHECK_CUDA(cudaEventDestroy(ev_e));
        CHECK_CUDA(cudaStreamDestroy(s_main));
        CHECK_CUDA(cudaStreamDestroy(s_mhc));
        CHECK_CUDA(cudaStreamDestroy(s_aux));
        return med;
    };

    std::printf("\n=== Gate 3: 40-Layer Cold-L2 Decode Graph ABBA + 0-ULP Parity (prios: greatest=%d mid=%d least=%d) ===\n",
                greatest_prio, mid_prio, least_prio);
    struct Case { int m; unsigned long long ar_ns; unsigned long long w1w3_ns; };
    const Case cases[] = {
        {2,  6000ull, 100000ull},
        {4, 20000ull, 150000ull},
        {6, 20000ull, 180000ull},
    };
    const Arm arms[] = {
        Arm::V080Base, Arm::PhaseAPrioLo, Arm::PhaseBAttnOnly,
        Arm::PhaseBFfnOnly, Arm::PhaseBFullNoPrio, Arm::PhaseBFull, Arm::OracleNoMhc
    };
    constexpr int kNumArms = static_cast<int>(sizeof(arms) / sizeof(arms[0]));
    for (const auto& c : cases) {
        prep_peer_shards(c.m);
        std::printf("\nM=%d (ar_wait=%llu us, w1w3=%llu us/L):\n", c.m, c.ar_ns / 1000ull, c.w1w3_ns / 1000ull);
        std::vector<float> ref_out;
        float fwd[kNumArms] = {};
        float rev[kNumArms] = {};

        // Forward sweep (A -> B1..B6), collecting 0-ULP outputs on every non-oracle arm
        for (int i = 0; i < kNumArms; ++i) {
            std::vector<float> dump;
            fwd[i] = measure_arm(arms[i], c.m, c.ar_ns, c.w1w3_ns,
                                 (arms[i] == Arm::OracleNoMhc) ? nullptr : &dump);
            if (i == 0) {
                ref_out = std::move(dump);
            } else if (arms[i] != Arm::OracleNoMhc) {
                // Compare only active rows [0..c.m) x 24 per sublayer across all 80 sublayers
                for (int sub = 0; sub < kSub; ++sub) {
                    const size_t base_off = static_cast<size_t>(sub) * sh::kMaxRows * 24;
                    const size_t n = static_cast<size_t>(c.m) * 24;
                    std::vector<float> r_sl(ref_out.begin() + base_off, ref_out.begin() + base_off + n);
                    std::vector<float> g_sl(dump.begin() + base_off, dump.begin() + base_off + n);
                    if (!compare_bits(r_sl, g_sl, arm_name(arms[i]))) std::exit(1);
                }
            }
        }
        // Reverse sweep (B6..B1 -> A) for symmetric ABBA + A/A drift
        for (int i = kNumArms - 1; i >= 0; --i) {
            rev[i] = measure_arm(arms[i], c.m, c.ar_ns, c.w1w3_ns, nullptr);
        }

        const float base_aa_drift = rev[0] - fwd[0];
        const float base_abba = 0.5f * (fwd[0] + rev[0]);
        std::printf("  A/A drift (v080_base rev - fwd): %+7.3f ms (fwd=%.3f, rev=%.3f)\n",
                    base_aa_drift, fwd[0], rev[0]);
        for (int i = 0; i < kNumArms; ++i) {
            const float abba = 0.5f * (fwd[i] + rev[i]);
            const char* parity = (arms[i] == Arm::OracleNoMhc) ? "positive-ctrl" : "0-ULP (80L)";
            std::printf("  %s  ABBA=%7.3f ms (fwd=%7.3f rev=%7.3f)  delta=%+7.3f ms  [%s]\n",
                        arm_name(arms[i]), abba, fwd[i], rev[i], abba - base_abba, parity);
        }
        const float oracle_abba = 0.5f * (fwd[kNumArms - 1] + rev[kNumArms - 1]);
        if (oracle_abba >= base_abba - 0.15f) {
            std::fprintf(stderr, "FAIL Gate 3 positive control: oracle_no_mhc (%.3f) did not beat v080_base (%.3f) by >= 0.15 ms!\n",
                         oracle_abba, base_abba);
            std::exit(1);
        }
    }
    std::printf("\nPASS Gate 3: 40L cold-L2 ABBA + positive control + 0-ULP bit-exact across all 80 sublayers\n");
}

} // namespace
} // namespace ds41::runtime

int main() {
    using namespace ds41::runtime;
    namespace sh = ds41::mhc_sharded;
    Buf<__nv_bfloat16> d_h4(sh::kMaxRows * kWidth);
    Buf<float> d_bank(static_cast<size_t>(kSub) * kWsize);
    Buf<float> d_rsqrt(sh::kMaxRows), d_scale(3), d_bias(24);

    std::mt19937 rng(20261220u);
    std::vector<__nv_bfloat16> h_h4(sh::kMaxRows * kWidth);
    for (auto& v : h_h4) v = __float2bfloat16((int(rng() % 8192) - 4096) / 4096.0f);
    CHECK_CUDA(cudaMemcpy(d_h4.p, h_h4.data(), h_h4.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::vector<float> h_w(kWsize);
    for (int s = 0; s < kSub; ++s) {
        for (auto& v : h_w) v = (int(rng() % 65536) - 32768) / 777777.0f;
        CHECK_CUDA(cudaMemcpy(d_bank.p + static_cast<size_t>(s) * kWsize, h_w.data(),
                              h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    std::vector<float> h_rsq(sh::kMaxRows);
    for (int i = 0; i < sh::kMaxRows; ++i) h_rsq[i] = 0.015f + 0.001f * i;
    const float h_sc[3] = {0.25f, 0.30f, 0.20f};
    std::vector<float> h_bs(24);
    for (int i = 0; i < 24; ++i) h_bs[i] = -0.1f + 0.01f * i;
    CHECK_CUDA(cudaMemcpy(d_rsqrt.p, h_rsq.data(), h_rsq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_scale.p, h_sc, sizeof(h_sc), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bias.p, h_bs.data(), h_bs.size() * sizeof(float), cudaMemcpyHostToDevice));

    run_gate1_bit_exact(d_h4, d_bank, d_rsqrt, d_scale, d_bias);
    run_gate2_dmr_transport(d_h4, d_bank, d_rsqrt, d_scale, d_bias);
    run_gate3_40l_benchmark(d_h4, d_bank, d_rsqrt, d_scale, d_bias);
    return 0;
}
