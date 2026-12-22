// tests/test_mhc_sharded_gpu.cu — GB10 verification + 40-layer cold-L2 benchmark
// for DS41_MHC_SHARDED=1 (attention-only 3-group quarter-sharded mHC, 288 B/row/rank)
// and DS41_GRAPH_NODE_PRIO=1 (cudaGraphInstantiateFlagUseNodePriority, mid main,
// stock high side streams).
//
// Gate 1: Actual production Direct-MR kernels (4 x 30-CTA split30_dmr + 1-CTA
//         dmr_rx_sinkhorn) == production split40<1,true,true> across EVERY
//         M = 1, 2, 3, 4, 5, 6, 7, 8 x 80 cold FP32 matrices (0 bit diffs,
//         d_arrive == 0, d_grp_ctr == 0, wave_sync == 0).
// Gate 1b: The same for three ranks (DS41_TP3_RANK2_BALANCE=1): 36, 36 and 48
//         CTAs send 3, 3 and 4 whole sums, and all three receivers match.
// Gate 2:
//   2a) Concurrent 56-CTA QKV Direct-MR + 30-CTA mHC shard sharing
//       wave_sync->qkv_direct_mr_cta_done (86 CTAs) over a 4-rank fake ring
//       across EVERY M = 1..8 and 10 rotating steps (3+ full 3-slot ring wraps
//       with slot-poison checks, 0 bit diffs, QKV TX byte-identical to stock).
//   2b) CUDA graph capture & multi-replay across ring wraps (5 replays over 3
//       slots) instantiated with cudaGraphInstantiateFlagUseNodePriority for
//       M = 1, 3, 5, 7, 8 (0 bit diffs vs eager on every replay).
//   2c) M = 9 fallback: can_shard(M=9) == false, 56-CTA QKV Direct-MR with
//       extra_ctas=0 + unsharded split40<1,true> in both eager and graph replay
//       (QKV TX intact, elem_count == 9*448, grp_ctr untouched, 0 bit diffs).
// Gate 3: 40-layer cold-L2 decode CUDA graph comparing stock v0.8.0 (both off),
//         prio_only, attn_sharded_noprio, and the RC (DS41_GRAPH_NODE_PRIO=1 +
//         DS41_MHC_SHARDED=1 attention-only, stock high side streams) with
//         0-ULP parity across all 80 sublayers and oracle positive control.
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

constexpr int kLayers   = kNumLayers;          // 40
constexpr int kSub      = 2 * kNumLayers;      // 80
constexpr int kWidth    = 4 * kHiddenSize;     // 20480
constexpr int kWsize    = kWidth * 24;         // floats per hc_fn (1.966 MB)
constexpr int kTestMaxM = 9;                   // M=1..8 sharded + M=9 fallback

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

// Graph-capturable fake RDMA arrival + proxy send_done_seq advancement:
// reads published `*seq_in`, maps to active ring slot `sidx`, copies precomputed
// peer payloads `peer_payload[3, payload_floats]` into `ds->rx_buf[sidx][0..2] + byte_off`,
// and advances `ctrl->slots[sidx].send_done_seq = seq` so subsequent graph replays
// wrap cleanly across the 3-slot Direct-MR ring.
__global__ void fake_rdma_deliver_and_credit_kernel(
    ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    const uint64_t* __restrict__ seq_in,
    const float* __restrict__ peer_payload_3x, // [3, payload_floats]
    size_t byte_off,
    size_t payload_floats
) {
    const uint64_t seq  = *seq_in;
    const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
    const int tid = static_cast<int>(threadIdx.x);
    if (peer_payload_3x != nullptr && payload_floats > 0u) {
        for (int p = 0; p < 3; ++p) {
            float* dst = reinterpret_cast<float*>(ds->rx_buf[sidx][p] + byte_off);
            const float* src = peer_payload_3x + static_cast<size_t>(p) * payload_floats;
            for (size_t i = static_cast<size_t>(tid); i < payload_floats; i += blockDim.x) {
                __stcg(dst + i, src[i]);
            }
        }
        __threadfence();
    }
    __syncthreads();
    if (tid == 0) {
        ctrl->slots[sidx].send_done_seq = seq;
        __threadfence_system();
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

struct FakeRing4 {
    static constexpr size_t kSlotBytes = 16384u;
    Buf<ds41::comm::GpuDirectRingControl> d_ctrl[4];
    Buf<ds41::comm::GpuRingDevState> d_ds[4];
    Buf<ds41::wormhole::WormholeSharedWaveSync> d_ws[4];
    Buf<uint8_t> d_slab;
    uint8_t* tx_ptr[4][3]{};
    uint8_t* rx_ptr[4][3][3]{};
    uint64_t init_seq = 100ull;

    FakeRing4()
        : d_ctrl{Buf<ds41::comm::GpuDirectRingControl>(1), Buf<ds41::comm::GpuDirectRingControl>(1),
                 Buf<ds41::comm::GpuDirectRingControl>(1), Buf<ds41::comm::GpuDirectRingControl>(1)},
          d_ds{Buf<ds41::comm::GpuRingDevState>(1), Buf<ds41::comm::GpuRingDevState>(1),
               Buf<ds41::comm::GpuRingDevState>(1), Buf<ds41::comm::GpuRingDevState>(1)},
          d_ws{Buf<ds41::wormhole::WormholeSharedWaveSync>(1), Buf<ds41::wormhole::WormholeSharedWaveSync>(1),
               Buf<ds41::wormhole::WormholeSharedWaveSync>(1), Buf<ds41::wormhole::WormholeSharedWaveSync>(1)},
          d_slab(4u * 3u * 4u * kSlotBytes) {}

    void reset(uint64_t seq0, int world = 4) {
        init_seq = seq0;
        CHECK_CUDA(cudaMemset(d_slab.p, 0xA5, 4u * 3u * 4u * kSlotBytes));
        for (int r = 0; r < 4; ++r) {
            ds41::comm::GpuDirectRingControl h_ctrl{};
            ds41::comm::GpuRingDevState h_ds{};
            ds41::wormhole::WormholeSharedWaveSync h_ws{};
            h_ctrl.self_rank = static_cast<uint32_t>(r);
            h_ctrl.world_size = static_cast<uint32_t>(world);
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
            CHECK_CUDA(cudaMemcpy(d_ws[r].p, &h_ws, sizeof(h_ws), cudaMemcpyHostToDevice));
        }
    }
};

// Gate 1: Actual production Direct-MR kernels across EVERY M = 1..8 x 80 cold matrices.
void run_gate1_bit_exact(const Buf<__nv_bfloat16>& d_h4, const Buf<float>& d_bank,
                         const Buf<float>& d_rsqrt, const Buf<float>& d_scale, const Buf<float>& d_bias) {
    namespace sh = ds41::mhc_sharded;
    FakeRing4 ring;
    ring.reset(100ull);
    Buf<float> d_split(mhc_behind_ar::kMhcSplitScratchElems);
    Buf<uint32_t> d_arrive(32), d_grp_ctr(32);
    Buf<uint64_t> d_seq_out(4);
    Buf<float> d_pre_ref(sh::kMaxRows * 4), d_post_ref(sh::kMaxRows * 4), d_comb_ref(sh::kMaxRows * 16);
    Buf<float> d_pre_got(sh::kMaxRows * 4), d_post_got(sh::kMaxRows * 4), d_comb_got(sh::kMaxRows * 16);

    constexpr int qkv_row_u16 = kQLoraRank / 4 + kHeadDim / 4; // 448
    uint64_t step_seq = ring.init_seq;

    for (int m = 1; m <= sh::kMaxRows; ++m) {
        const size_t byte_off    = mhc_shard_payload_byte_off(m, qkv_row_u16);
        const size_t total_elems = static_cast<size_t>(m) * (qkv_row_u16 + sh::kPayloadU16PerRow);
        const size_t pay_bytes   = static_cast<size_t>(m) * sh::kPayloadBytesPerRow;
        for (int s = 0; s < kSub; ++s) {
            ++step_seq;
            const uint32_t sidx = ds41::comm::ring_slot_index(step_seq, ring.init_seq);
            const float* wl = d_bank.p + static_cast<size_t>(s) * kWsize;

            rt_mhc_project_hilo_tc_split40_kernel<1, true, true><<<dim3(3, 1, 40), 128>>>(
                d_h4.p, wl, d_split.p, m, kHiddenSize, d_arrive.p, d_rsqrt.p,
                d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
                d_pre_ref.p, d_post_ref.p, d_comb_ref.p);

            for (int r = 0; r < 4; ++r) {
                rt_mhc_shard_split30_dmr_kernel<<<dim3(sh::kShardGridX, 1, sh::kShardGridZ), 128>>>(
                    d_h4.p, wl, d_split.p, d_grp_ctr.p, m, kHiddenSize, r,
                    ring.d_ctrl[r].p, ring.d_ds[r].p, ring.d_ws[r].p, byte_off,
                    static_cast<uint32_t>(sh::kShardCtas), static_cast<uint64_t>(total_elems), 0u,
                    d_seq_out.p + r);
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            // Deliver peers' 288*M B payloads into rank 0's RX slot and advance credit
            for (int p = 0; p < 3; ++p) {
                const int src_r = ds41::comm::ring_peer_rank(0, p);
                CHECK_CUDA(cudaMemcpy(ring.rx_ptr[0][sidx][p] + byte_off,
                                      ring.tx_ptr[src_r][sidx] + byte_off,
                                      pay_bytes, cudaMemcpyDeviceToDevice));
            }
            for (int r = 0; r < 4; ++r) {
                fake_rdma_deliver_and_credit_kernel<<<1, 32>>>(
                    ring.d_ctrl[r].p, ring.d_ds[r].p, d_seq_out.p + r, nullptr, 0u, 0u);
            }
            rt_mhc_shard_dmr_rx_sinkhorn_kernel<<<1, 128>>>(
                ring.d_ds[0].p, d_seq_out.p + 0, byte_off, m, d_rsqrt.p,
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
            char tag[64];
            std::snprintf(tag, sizeof(tag), "gate1_m%d_sub%d", m, s);
            if (!compare_bits(ref, got, tag)) std::exit(1);
        }
        verify_ctr_zero(d_arrive.p, 1, "gate1_arrive");
        verify_ctr_zero(d_grp_ctr.p, sh::kGroupCtrs, "gate1_grp_ctr");
    }
    std::printf("PASS Gate 1: production Direct-MR split30 + rx_sinkhorn == split40, 0 bit diffs (EVERY M=1..8 x 80 cold matrices)\n");
}

// Gate 1b: three ranks one after the other on one GPU, each as receiver too, against the unsharded kernel.
void run_gate1b_three_ranks(const Buf<__nv_bfloat16>& d_h4, const Buf<float>& d_bank,
                            const Buf<float>& d_rsqrt, const Buf<float>& d_scale, const Buf<float>& d_bias) {
    namespace sh = ds41::mhc_sharded;
    FakeRing4 ring;
    ring.reset(100ull, 3);
    Buf<float> d_split(mhc_behind_ar::kMhcSplitScratchElems);
    Buf<uint32_t> d_arrive(32), d_grp_ctr(32);
    Buf<uint64_t> d_seq_out(3);
    Buf<float> d_ref(sh::kMaxRows * 24), d_got(sh::kMaxRows * 24);
    uint64_t step_seq = ring.init_seq;
    for (int m = 1; m <= sh::kMaxRows; ++m) {
        const size_t slot_elems = sh::shard_slot_elems(3, m, 0);
        const size_t n = static_cast<size_t>(m) * 24u;
        std::vector<float> ref(n), got(n);
        for (int s = 0; s < kSub; ++s) {
            ++step_seq;
            const uint32_t sidx = ds41::comm::ring_slot_index(step_seq, ring.init_seq);
            const float* wl = d_bank.p + static_cast<size_t>(s) * kWsize;
            rt_mhc_project_hilo_tc_split40_kernel<1, true, true><<<dim3(3, 1, 40), 128>>>(
                d_h4.p, wl, d_split.p, m, kHiddenSize, d_arrive.p, d_rsqrt.p,
                d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
                d_ref.p, d_ref.p + m * 4, d_ref.p + m * 8);
            for (int r = 0; r < 3; ++r) {
                launch_mhc_shard_tx(3, r, d_h4.p, wl, d_split.p, d_grp_ctr.p, m, kHiddenSize,
                                    ring.d_ctrl[r].p, ring.d_ds[r].p, ring.d_ws[r].p, sh::tp3_payload_byte_off(r, m),
                                    static_cast<uint32_t>(sh::shard_ctas(3, r)), static_cast<uint64_t>(slot_elems), 0u,
                                    d_seq_out.p + r, nullptr);
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            for (int self = 0; self < 3; ++self) {
                for (int r = 0; r < 3; ++r) {
                    if (r == self) continue;
                    CHECK_CUDA(cudaMemcpy(ring.rx_ptr[self][sidx][ds41::tp::peer_index(self, r, 3)], ring.tx_ptr[r][sidx],
                                          slot_elems * sizeof(uint16_t), cudaMemcpyDeviceToDevice));
                }
                fake_rdma_deliver_and_credit_kernel<<<1, 32>>>(
                    ring.d_ctrl[self].p, ring.d_ds[self].p, d_seq_out.p + self, nullptr, 0u, 0u);
            }
            CHECK_CUDA(cudaMemcpy(ref.data(), d_ref.p, n * sizeof(float), cudaMemcpyDeviceToHost));
            for (int self = 0; self < 3; ++self) {
                CHECK_CUDA(cudaMemset(d_got.p, 0xA5, n * sizeof(float)));
                launch_mhc_shard_rx(3, ring.d_ds[self].p, d_seq_out.p + self, m, d_rsqrt.p,
                                    d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
                                    d_got.p, d_got.p + m * 4, d_got.p + m * 8, nullptr);
                CHECK_CUDA(cudaMemcpy(got.data(), d_got.p, n * sizeof(float), cudaMemcpyDeviceToHost));
                char tag[64];
                std::snprintf(tag, sizeof(tag), "gate1b_m%d_sub%d_rank%d", m, s, self);
                if (!compare_bits(ref, got, tag)) std::exit(1);
            }
        }
        verify_ctr_zero(d_arrive.p, 1, "gate1b_arrive");
        verify_ctr_zero(d_grp_ctr.p, sh::kOutBlocks * sh::kTp3MaxSums, "gate1b_grp_ctr");
    }
    std::printf("PASS Gate 1b: three ranks (3 + 3 + 4 sums) == split40 on all three receivers, 0 bit diffs (EVERY M=1..8 x 80 cold matrices)\n");
}

// Gate 2: Concurrent 86-CTA QKV+mHC Direct-MR wave sync for EVERY M=1..8,
// 3-slot ring wrap (10 steps), CUDA graph capture/replay with UseNodePriority,
// and M=9 fallback in both eager and graph replay.
void run_gate2_dmr_transport(const Buf<__nv_bfloat16>& d_h4, const Buf<float>& d_bank,
                             const Buf<float>& d_rsqrt, const Buf<float>& d_scale, const Buf<float>& d_bias) {
    namespace sh = ds41::mhc_sharded;
    constexpr int qr_local = kQLoraRank / 4; // 320
    constexpr int kv_local = kHeadDim / 4;   // 128
    constexpr int qkv_row_u16 = qr_local + kv_local; // 448

    Buf<uint8_t> d_act_fp8(kTestMaxM * kHiddenSize), d_act_sc(kTestMaxM * (kHiddenSize / 32));
    Buf<uint8_t> d_wqa(kQLoraRank * kHiddenSize), d_sqa(kQLoraRank * (kHiddenSize / 32));
    Buf<uint8_t> d_wkv(kHeadDim * kHiddenSize), d_skv(kHeadDim * (kHiddenSize / 32));
    Buf<__nv_bfloat16> d_qkv_dummy(kTestMaxM * qkv_row_u16);
    {
        std::mt19937 rng(42);
        std::vector<uint8_t> tmp(kQLoraRank * kHiddenSize);
        for (auto& b : tmp) b = static_cast<uint8_t>((rng() % 29) + 1);
        CHECK_CUDA(cudaMemcpy(d_wqa.p, tmp.data(), tmp.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wkv.p, tmp.data(), kHeadDim * kHiddenSize, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_act_fp8.p, tmp.data(), kTestMaxM * kHiddenSize, cudaMemcpyHostToDevice));
        std::fill(tmp.begin(), tmp.begin() + kQLoraRank * (kHiddenSize / 32), 127u);
        CHECK_CUDA(cudaMemcpy(d_sqa.p, tmp.data(), kQLoraRank * (kHiddenSize / 32), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_skv.p, tmp.data(), kHeadDim * (kHiddenSize / 32), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_act_sc.p, tmp.data(), kTestMaxM * (kHiddenSize / 32), cudaMemcpyHostToDevice));
    }

    FakeRing4 ring;
    ring.reset(100ull);
    Buf<uint64_t> d_seq_out(4);
    Buf<float> d_split(mhc_behind_ar::kMhcSplitScratchElems);
    Buf<uint32_t> d_arrive(32), d_grp_ctr(32);
    Buf<float> d_pre_ref(kTestMaxM * 4), d_post_ref(kTestMaxM * 4), d_comb_ref(kTestMaxM * 16);
    Buf<float> d_pre_got(kTestMaxM * 4), d_post_got(kTestMaxM * 4), d_comb_got(kTestMaxM * 16);

    int least_prio = 0, greatest_prio = 0;
    CHECK_CUDA(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    const auto sp = mhc_behind_ar::resolve_stream_priorities(least_prio, greatest_prio, /*node_prio=*/true, /*mhc_low=*/false);

    cudaStream_t s_main{}, s_mhc{};
    cudaEvent_t ev_fork{}, ev_tx{}, ev_ja{};
    CHECK_CUDA(cudaStreamCreateWithPriority(&s_main, cudaStreamDefault, sp.main_prio));
    CHECK_CUDA(cudaStreamCreateWithPriority(&s_mhc, cudaStreamNonBlocking, sp.mhc_prio));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_tx, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_ja, cudaEventDisableTiming));

    // --- 2a: Eager 4-rank 86-CTA wave sync across EVERY M=1..8 + 3+ ring wraps ---
    const int step_ms[10] = {1, 2, 3, 4, 5, 6, 7, 8, 3, 7};
    for (int step = 0; step < 10; ++step) {
        const int m = step_ms[step];
        const float* wl = d_bank.p + static_cast<size_t>(step) * kWsize;
        const size_t qkv_elems   = static_cast<size_t>(m) * qkv_row_u16;
        const size_t total_elems = qkv_elems + static_cast<size_t>(m) * sh::kPayloadU16PerRow;
        const size_t byte_off    = mhc_shard_payload_byte_off(m, qkv_row_u16);
        const uint64_t expected_seq = ring.init_seq + static_cast<uint64_t>(step + 1);
        const uint32_t sidx = ds41::comm::ring_slot_index(expected_seq, ring.init_seq);

        // Poison the active slot on all 4 ranks before writing so stale wrap bytes cannot pass
        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaMemset(ring.tx_ptr[r][sidx], 0x5A, FakeRing4::kSlotBytes));
            for (int p = 0; p < 3; ++p) {
                CHECK_CUDA(cudaMemset(ring.rx_ptr[r][sidx][p], 0x5A, FakeRing4::kSlotBytes));
            }
        }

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

        // Run all 4 ranks' concurrent QKV (56 CTAs) + mHC shard (30 CTAs) -> 86-CTA shared wave sync
        for (int r = 0; r < 4; ++r) {
            Buf<__nv_bfloat16> d_qkv_ref(qkv_elems);
            CHECK_CUDA(ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
                d_act_fp8.p, d_act_sc.p, d_wqa.p, d_sqa.p, d_wkv.p, d_skv.p,
                d_qkv_ref.p, m, qr_local, kv_local, kHiddenSize, r * qr_local, r * kv_local, s_main));
            CHECK_CUDA(cudaStreamSynchronize(s_main));

            ds41::decode_fused::QkvDirectMrSink sink{};
            sink.ring_ctrl           = ring.d_ctrl[r].p;
            sink.ring_ds             = ring.d_ds[r].p;
            sink.wave_sync           = ring.d_ws[r].p;
            sink.flags               = 0u;
            sink.extra_ctas          = static_cast<uint32_t>(sh::kShardCtas);
            sink.elem_count_override = static_cast<uint64_t>(total_elems);
            sink.seq_out             = d_seq_out.p + r;

            CHECK_CUDA(cudaEventRecord(ev_fork, s_main));
            CHECK_CUDA(cudaStreamWaitEvent(s_mhc, ev_fork, 0));
            rt_mhc_shard_split30_dmr_kernel<<<dim3(sh::kShardGridX, 1, sh::kShardGridZ), 128, 0, s_mhc>>>(
                d_h4.p, wl, d_split.p, d_grp_ctr.p, m, kHiddenSize, r,
                ring.d_ctrl[r].p, ring.d_ds[r].p, ring.d_ws[r].p, byte_off,
                56u + static_cast<uint32_t>(sh::kShardCtas), static_cast<uint64_t>(total_elems), 0u,
                d_seq_out.p + r);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaEventRecord(ev_tx, s_mhc));
            CHECK_CUDA(ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
                d_act_fp8.p, d_act_sc.p, d_wqa.p, d_sqa.p, d_wkv.p, d_skv.p,
                d_qkv_dummy.p, m, qr_local, kv_local, kHiddenSize, r * qr_local, r * kv_local,
                s_main, -1, sink));
            CHECK_CUDA(cudaStreamWaitEvent(s_main, ev_tx, 0));
            CHECK_CUDA(cudaStreamSynchronize(s_main));

            uint64_t got_seq = 0ull;
            CHECK_CUDA(cudaMemcpy(&got_seq, d_seq_out.p + r, sizeof(got_seq), cudaMemcpyDeviceToHost));
            ds41::comm::GpuDirectRingControl h_ctrl{};
            CHECK_CUDA(cudaMemcpy(&h_ctrl, ring.d_ctrl[r].p, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
            if (got_seq != expected_seq || h_ctrl.slots[sidx].elem_count != total_elems) {
                std::fprintf(stderr, "FAIL gate2a step=%d m=%d rank=%d seq=%llu!=%llu elems=%llu!=%zu\n",
                             step, m, r, (unsigned long long)got_seq, (unsigned long long)expected_seq,
                             (unsigned long long)h_ctrl.slots[sidx].elem_count, total_elems);
                std::exit(1);
            }
            h_ctrl.slots[sidx].send_done_seq = expected_seq;
            CHECK_CUDA(cudaMemcpy(ring.d_ctrl[r].p, &h_ctrl, sizeof(h_ctrl), cudaMemcpyHostToDevice));

            ds41::wormhole::WormholeSharedWaveSync h_ws{};
            CHECK_CUDA(cudaMemcpy(&h_ws, ring.d_ws[r].p, sizeof(h_ws), cudaMemcpyDeviceToHost));
            if (h_ws.qkv_direct_mr_cta_done != 0u) {
                std::fprintf(stderr, "FAIL gate2a wave_sync leaked %u\n", h_ws.qkv_direct_mr_cta_done);
                std::exit(1);
            }
            verify_ctr_zero(d_grp_ctr.p, sh::kGroupCtrs, "gate2a_grp_ctr");

            std::vector<uint8_t> h_qkv_ref(qkv_elems * 2), h_qkv_tx(qkv_elems * 2);
            CHECK_CUDA(cudaMemcpy(h_qkv_ref.data(), d_qkv_ref.p, h_qkv_ref.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_qkv_tx.data(), ring.tx_ptr[r][sidx], h_qkv_tx.size(), cudaMemcpyDeviceToHost));
            if (std::memcmp(h_qkv_ref.data(), h_qkv_tx.data(), h_qkv_ref.size()) != 0) {
                std::fprintf(stderr, "FAIL gate2a step=%d m=%d rank=%d QKV TX bytes corrupted!\n", step, m, r);
                std::exit(1);
            }
        }

        // Simulate RDMA 1-hop exchange
        const size_t xfer_bytes = total_elems * sizeof(uint16_t);
        for (int dst_r = 0; dst_r < 4; ++dst_r) {
            for (int p = 0; p < 3; ++p) {
                const int src_r = ds41::comm::ring_peer_rank(dst_r, p);
                CHECK_CUDA(cudaMemcpy(ring.rx_ptr[dst_r][sidx][p], ring.tx_ptr[src_r][sidx],
                                      xfer_bytes, cudaMemcpyDeviceToDevice));
            }
        }

        // Verify 1-CTA RX+Sinkhorn on every rank matches reference with 0 bit diffs
        for (int r = 0; r < 4; ++r) {
            rt_mhc_shard_dmr_rx_sinkhorn_kernel<<<1, 128, 0, s_mhc>>>(
                ring.d_ds[r].p, d_seq_out.p + r, byte_off, m, d_rsqrt.p,
                d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
                d_pre_got.p, d_post_got.p, d_comb_got.p);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaStreamSynchronize(s_mhc));
            std::vector<float> got(m * 24);
            CHECK_CUDA(cudaMemcpy(got.data(), d_pre_got.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data() + m * 4, d_post_got.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data() + m * 8, d_comb_got.p, m * 16 * sizeof(float), cudaMemcpyDeviceToHost));
            char tag[64];
            std::snprintf(tag, sizeof(tag), "gate2a_step%d_m%d_r%d", step, m, r);
            if (!compare_bits(ref, got, tag)) std::exit(1);
        }
    }
    std::printf("PASS Gate 2a: Direct-MR 86-CTA wave sync (56 QKV + 30 mHC) + 1-CTA RX Sinkhorn, EVERY M=1..8 x 10 steps (3+ ring wraps), 0 bit diffs\n");

    // --- 2b: CUDA graph capture & multi-replay across ring wraps (UseNodePriority) ---
    const int graph_ms[] = {1, 3, 5, 7, 8};
    for (int m : graph_ms) {
        const float* wl = d_bank.p + static_cast<size_t>(m) * kWsize;
        const size_t qkv_elems   = static_cast<size_t>(m) * qkv_row_u16;
        const size_t total_elems = qkv_elems + static_cast<size_t>(m) * sh::kPayloadU16PerRow;
        const size_t byte_off    = mhc_shard_payload_byte_off(m, qkv_row_u16);
        const size_t pay_floats  = static_cast<size_t>(m) * sh::kPayloadFloatsPerRow;
        const size_t pay_bytes   = static_cast<size_t>(m) * sh::kPayloadBytesPerRow;

        // Reference unsharded mHC + stock QKV for rank 0
        rt_mhc_project_hilo_tc_split40_kernel<1, true, true><<<dim3(3, 1, 40), 128, 0, s_main>>>(
            d_h4.p, wl, d_split.p, m, kHiddenSize, d_arrive.p, d_rsqrt.p,
            d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
            d_pre_ref.p, d_post_ref.p, d_comb_ref.p);
        Buf<__nv_bfloat16> d_qkv_ref(qkv_elems);
        CHECK_CUDA(ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
            d_act_fp8.p, d_act_sc.p, d_wqa.p, d_sqa.p, d_wkv.p, d_skv.p,
            d_qkv_ref.p, m, qr_local, kv_local, kHiddenSize, 0, 0, s_main));
        CHECK_CUDA(cudaStreamSynchronize(s_main));
        std::vector<float> ref(m * 24);
        CHECK_CUDA(cudaMemcpy(ref.data(), d_pre_ref.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref.data() + m * 4, d_post_ref.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref.data() + m * 8, d_comb_ref.p, m * 16 * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> h_qkv_ref(qkv_elems * 2);
        CHECK_CUDA(cudaMemcpy(h_qkv_ref.data(), d_qkv_ref.p, h_qkv_ref.size(), cudaMemcpyDeviceToHost));

        // Precompute peer ranks' (1, 2, 3) exact 288*M B payloads in peer order for rank 0
        ring.reset(200ull);
        Buf<float> d_peers(3u * pay_floats);
        for (int p = 0; p < 3; ++p) {
            const int src_r = ds41::comm::ring_peer_rank(0, p);
            rt_mhc_shard_split30_dmr_kernel<<<dim3(sh::kShardGridX, 1, sh::kShardGridZ), 128, 0, s_main>>>(
                d_h4.p, wl, d_split.p, d_grp_ctr.p, m, kHiddenSize, src_r,
                ring.d_ctrl[src_r].p, ring.d_ds[src_r].p, ring.d_ws[src_r].p, byte_off,
                static_cast<uint32_t>(sh::kShardCtas), static_cast<uint64_t>(total_elems), 0u,
                d_seq_out.p + src_r);
            CHECK_CUDA(cudaStreamSynchronize(s_main));
            const uint32_t s0 = ds41::comm::ring_slot_index(ring.init_seq + 1ull, ring.init_seq);
            CHECK_CUDA(cudaMemcpy(d_peers.p + static_cast<size_t>(p) * pay_floats,
                                  ring.tx_ptr[src_r][s0] + byte_off,
                                  pay_bytes, cudaMemcpyDeviceToDevice));
        }

        // Reset rank 0 ring cleanly and capture 1-step graph using UseNodePriority
        ring.reset(300ull);
        ds41::decode_fused::QkvDirectMrSink sink{};
        sink.ring_ctrl           = ring.d_ctrl[0].p;
        sink.ring_ds             = ring.d_ds[0].p;
        sink.wave_sync           = ring.d_ws[0].p;
        sink.flags               = 0u;
        sink.extra_ctas          = static_cast<uint32_t>(sh::kShardCtas);
        sink.elem_count_override = static_cast<uint64_t>(total_elems);
        sink.seq_out             = d_seq_out.p + 0;

        cudaGraph_t g{};
        CHECK_CUDA(cudaStreamBeginCapture(s_main, cudaStreamCaptureModeThreadLocal));
        CHECK_CUDA(cudaEventRecord(ev_fork, s_main));
        CHECK_CUDA(cudaStreamWaitEvent(s_mhc, ev_fork, 0));
        rt_mhc_shard_split30_dmr_kernel<<<dim3(sh::kShardGridX, 1, sh::kShardGridZ), 128, 0, s_mhc>>>(
            d_h4.p, wl, d_split.p, d_grp_ctr.p, m, kHiddenSize, 0,
            ring.d_ctrl[0].p, ring.d_ds[0].p, ring.d_ws[0].p, byte_off,
            56u + static_cast<uint32_t>(sh::kShardCtas), static_cast<uint64_t>(total_elems), 0u,
            d_seq_out.p + 0);
        CHECK_CUDA(cudaEventRecord(ev_tx, s_mhc));
        CHECK_CUDA(ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
            d_act_fp8.p, d_act_sc.p, d_wqa.p, d_sqa.p, d_wkv.p, d_skv.p,
            d_qkv_dummy.p, m, qr_local, kv_local, kHiddenSize, 0, 0, s_main, -1, sink));
        CHECK_CUDA(cudaStreamWaitEvent(s_main, ev_tx, 0));
        fake_rdma_deliver_and_credit_kernel<<<1, 128, 0, s_main>>>(
            ring.d_ctrl[0].p, ring.d_ds[0].p, d_seq_out.p + 0, d_peers.p, byte_off, pay_floats);
        CHECK_CUDA(cudaEventRecord(ev_fork, s_main));
        CHECK_CUDA(cudaStreamWaitEvent(s_mhc, ev_fork, 0));
        rt_mhc_shard_dmr_rx_sinkhorn_kernel<<<1, 128, 0, s_mhc>>>(
            ring.d_ds[0].p, d_seq_out.p + 0, byte_off, m, d_rsqrt.p,
            d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
            d_pre_got.p, d_post_got.p, d_comb_got.p);
        CHECK_CUDA(cudaEventRecord(ev_ja, s_mhc));
        CHECK_CUDA(cudaStreamWaitEvent(s_main, ev_ja, 0));
        CHECK_CUDA(cudaStreamEndCapture(s_main, &g));

        cudaGraphExec_t exec{};
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
        CHECK_CUDA(cudaGraphInstantiate(&exec, g, static_cast<unsigned long long>(cudaGraphInstantiateFlagUseNodePriority)));
#else
        CHECK_CUDA(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
#endif
        CHECK_CUDA(cudaGraphDestroy(g));

        // Replay 5 times across 3 rotating ring slots (slot 0, 1, 2, 0, 1 -> full ring wrap!)
        for (int rep = 0; rep < 5; ++rep) {
            CHECK_CUDA(cudaMemset(d_pre_got.p, 0, m * 4 * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_post_got.p, 0, m * 4 * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_comb_got.p, 0, m * 16 * sizeof(float)));
            CHECK_CUDA(cudaGraphLaunch(exec, s_main));
            CHECK_CUDA(cudaStreamSynchronize(s_main));

            const uint64_t expected_seq = ring.init_seq + static_cast<uint64_t>(rep + 1);
            const uint32_t sidx = ds41::comm::ring_slot_index(expected_seq, ring.init_seq);
            uint64_t got_seq = 0ull;
            CHECK_CUDA(cudaMemcpy(&got_seq, d_seq_out.p + 0, sizeof(got_seq), cudaMemcpyDeviceToHost));
            if (got_seq != expected_seq) {
                std::fprintf(stderr, "FAIL gate2b graph m=%d rep=%d seq=%llu!=%llu\n",
                             m, rep, (unsigned long long)got_seq, (unsigned long long)expected_seq);
                std::exit(1);
            }
            std::vector<uint8_t> h_qkv_tx(qkv_elems * 2);
            CHECK_CUDA(cudaMemcpy(h_qkv_tx.data(), ring.tx_ptr[0][sidx], h_qkv_tx.size(), cudaMemcpyDeviceToHost));
            if (std::memcmp(h_qkv_ref.data(), h_qkv_tx.data(), h_qkv_ref.size()) != 0) {
                std::fprintf(stderr, "FAIL gate2b graph m=%d rep=%d QKV TX mismatch\n", m, rep);
                std::exit(1);
            }
            std::vector<float> got(m * 24);
            CHECK_CUDA(cudaMemcpy(got.data(), d_pre_got.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data() + m * 4, d_post_got.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data() + m * 8, d_comb_got.p, m * 16 * sizeof(float), cudaMemcpyDeviceToHost));
            char tag[64];
            std::snprintf(tag, sizeof(tag), "gate2b_graph_m%d_rep%d", m, rep);
            if (!compare_bits(ref, got, tag)) std::exit(1);
        }
        verify_ctr_zero(d_grp_ctr.p, sh::kGroupCtrs, "gate2b_grp_ctr");
        CHECK_CUDA(cudaGraphExecDestroy(exec));
    }
    std::printf("PASS Gate 2b: CUDA graph capture + 5x ring-wrap replay (UseNodePriority) for M=1,3,5,7,8, 0 bit diffs vs eager\n");

    // --- 2c: M=9 fallback (eager + graph replay) ---
    {
        sh::ShardPolicyInput pol{};
        pol.enabled = true; pol.binv = true; pol.deferred = true; pol.onthefly_f32 = true;
        pol.p41a_terms = false; pol.paired = true; pol.rows = 9; pol.hidden = kHiddenSize;
        pol.world = kWorldSize; pol.transport_ok = true;
        if (sh::can_shard(pol)) {
            std::fprintf(stderr, "FAIL gate2c: can_shard(M=9) must be false!\n");
            std::exit(1);
        }
        const int m = 9;
        const float* wl = d_bank.p + 9u * kWsize;
        const size_t qkv_elems = static_cast<size_t>(m) * qkv_row_u16;

        // Reference unsharded split40<1, true> (unpaired, exact M=9 production kernel) + stock QKV
        rt_mhc_project_hilo_tc_split40_kernel<1, true><<<dim3(3, 1, 40), 128, 0, s_main>>>(
            d_h4.p, wl, d_split.p, m, kHiddenSize, d_arrive.p, d_rsqrt.p,
            d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
            d_pre_ref.p, d_post_ref.p, d_comb_ref.p);
        Buf<__nv_bfloat16> d_qkv_ref(qkv_elems);
        CHECK_CUDA(ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
            d_act_fp8.p, d_act_sc.p, d_wqa.p, d_sqa.p, d_wkv.p, d_skv.p,
            d_qkv_ref.p, m, qr_local, kv_local, kHiddenSize, 0, 0, s_main));
        CHECK_CUDA(cudaStreamSynchronize(s_main));
        std::vector<float> ref(m * 24);
        CHECK_CUDA(cudaMemcpy(ref.data(), d_pre_ref.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref.data() + m * 4, d_post_ref.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref.data() + m * 8, d_comb_ref.p, m * 16 * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> h_qkv_ref(qkv_elems * 2);
        CHECK_CUDA(cudaMemcpy(h_qkv_ref.data(), d_qkv_ref.p, h_qkv_ref.size(), cudaMemcpyDeviceToHost));

        // Fallback path: QKV Direct-MR (extra_ctas=0, elem_count_override=0) + unsharded split40 on s_mhc_
        ring.reset(400ull);
        ds41::decode_fused::QkvDirectMrSink sink{};
        sink.ring_ctrl = ring.d_ctrl[0].p;
        sink.ring_ds   = ring.d_ds[0].p;
        sink.wave_sync = ring.d_ws[0].p;
        sink.flags     = 0u;
        sink.seq_out   = d_seq_out.p + 0;

        auto run_m9_fallback_body = [&]() {
            CHECK_CUDA(ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
                d_act_fp8.p, d_act_sc.p, d_wqa.p, d_sqa.p, d_wkv.p, d_skv.p,
                d_qkv_dummy.p, m, qr_local, kv_local, kHiddenSize, 0, 0, s_main, -1, sink));
            fake_rdma_deliver_and_credit_kernel<<<1, 32, 0, s_main>>>(
                ring.d_ctrl[0].p, ring.d_ds[0].p, d_seq_out.p + 0, nullptr, 0u, 0u);
            CHECK_CUDA(cudaEventRecord(ev_fork, s_main));
            CHECK_CUDA(cudaStreamWaitEvent(s_mhc, ev_fork, 0));
            rt_mhc_project_hilo_tc_split40_kernel<1, true><<<dim3(3, 1, 40), 128, 0, s_mhc>>>(
                d_h4.p, wl, d_split.p, m, kHiddenSize, d_arrive.p, d_rsqrt.p,
                d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
                d_pre_got.p, d_post_got.p, d_comb_got.p);
            CHECK_CUDA(cudaEventRecord(ev_ja, s_mhc));
            CHECK_CUDA(cudaStreamWaitEvent(s_main, ev_ja, 0));
        };

        // Eager M=9 fallback
        run_m9_fallback_body();
        CHECK_CUDA(cudaStreamSynchronize(s_main));
        {
            const uint32_t sidx = ds41::comm::ring_slot_index(ring.init_seq + 1ull, ring.init_seq);
            ds41::comm::GpuDirectRingControl h_ctrl{};
            CHECK_CUDA(cudaMemcpy(&h_ctrl, ring.d_ctrl[0].p, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
            if (h_ctrl.slots[sidx].elem_count != qkv_elems) {
                std::fprintf(stderr, "FAIL gate2c eager M=9 elem_count=%llu!=%zu\n",
                             (unsigned long long)h_ctrl.slots[sidx].elem_count, qkv_elems);
                std::exit(1);
            }
            std::vector<uint8_t> h_qkv_tx(qkv_elems * 2);
            CHECK_CUDA(cudaMemcpy(h_qkv_tx.data(), ring.tx_ptr[0][sidx], h_qkv_tx.size(), cudaMemcpyDeviceToHost));
            if (std::memcmp(h_qkv_ref.data(), h_qkv_tx.data(), h_qkv_ref.size()) != 0) {
                std::fprintf(stderr, "FAIL gate2c eager M=9 QKV TX mismatch\n");
                std::exit(1);
            }
            std::vector<float> got(m * 24);
            CHECK_CUDA(cudaMemcpy(got.data(), d_pre_got.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data() + m * 4, d_post_got.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data() + m * 8, d_comb_got.p, m * 16 * sizeof(float), cudaMemcpyDeviceToHost));
            if (!compare_bits(ref, got, "gate2c_eager_m9")) std::exit(1);
        }

        // Graph replay M=9 fallback (4 replays across ring wrap)
        cudaGraph_t g{};
        CHECK_CUDA(cudaStreamBeginCapture(s_main, cudaStreamCaptureModeThreadLocal));
        run_m9_fallback_body();
        CHECK_CUDA(cudaStreamEndCapture(s_main, &g));
        cudaGraphExec_t exec{};
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
        CHECK_CUDA(cudaGraphInstantiate(&exec, g, static_cast<unsigned long long>(cudaGraphInstantiateFlagUseNodePriority)));
#else
        CHECK_CUDA(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
#endif
        CHECK_CUDA(cudaGraphDestroy(g));
        for (int rep = 0; rep < 4; ++rep) {
            CHECK_CUDA(cudaMemset(d_pre_got.p, 0, m * 4 * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_post_got.p, 0, m * 4 * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_comb_got.p, 0, m * 16 * sizeof(float)));
            CHECK_CUDA(cudaGraphLaunch(exec, s_main));
            CHECK_CUDA(cudaStreamSynchronize(s_main));
            std::vector<float> got(m * 24);
            CHECK_CUDA(cudaMemcpy(got.data(), d_pre_got.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data() + m * 4, d_post_got.p, m * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got.data() + m * 8, d_comb_got.p, m * 16 * sizeof(float), cudaMemcpyDeviceToHost));
            if (!compare_bits(ref, got, "gate2c_graph_m9")) std::exit(1);
        }
        verify_ctr_zero(d_arrive.p, 1, "gate2c_arrive");
        verify_ctr_zero(d_grp_ctr.p, sh::kGroupCtrs, "gate2c_grp_ctr");
        CHECK_CUDA(cudaGraphExecDestroy(exec));
    }
    std::printf("PASS Gate 2c: M=9 fallback (eager + 4x graph replay across ring wrap), 0 bit diffs, grp_ctr untouched\n");

    CHECK_CUDA(cudaEventDestroy(ev_fork));
    CHECK_CUDA(cudaEventDestroy(ev_tx));
    CHECK_CUDA(cudaEventDestroy(ev_ja));
    CHECK_CUDA(cudaStreamDestroy(s_main));
    CHECK_CUDA(cudaStreamDestroy(s_mhc));
}

enum class Arm {
    V080Base,
    PrioOnly,
    AttnShardedNoPrio,
    RcAttnShardedPrio,
    OracleNoMhc
};
const char* arm_name(Arm a) {
    switch (a) {
        case Arm::V080Base:          return "v080_base            ";
        case Arm::PrioOnly:          return "prio_only            ";
        case Arm::AttnShardedNoPrio: return "attn_sharded_noprio  ";
        case Arm::RcAttnShardedPrio: return "rc_attn_sharded_prio ";
        case Arm::OracleNoMhc:       return "oracle_no_mhc        ";
    }
    return "?";
}

void run_gate3_40l_benchmark(const Buf<__nv_bfloat16>& d_h4, const Buf<float>& d_bank,
                             const Buf<float>& d_rsqrt, const Buf<float>& d_scale, const Buf<float>& d_bias) {
    namespace sh = ds41::mhc_sharded;
    int least_prio = 0, greatest_prio = 0;
    CHECK_CUDA(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    const int mid_prio = (least_prio + greatest_prio) / 2;
    constexpr int qkv_row_u16 = kQLoraRank / 4 + kHeadDim / 4; // 448

    // 512 MiB cold DRAM pool for realistic GEMV streaming
    constexpr size_t kPoolBytes = 512ull << 20;
    Buf<uint4> d_pool(kPoolBytes / sizeof(uint4));
    Buf<float> d_sink(512);
    Buf<float> d_split(mhc_behind_ar::kMhcSplitScratchElems);
    Buf<uint32_t> d_arrive(32), d_grp_ctr(32);
    Buf<uint64_t> d_seq_out(4);
    FakeRing4 ring;

    // Precomputed peer payloads [kLayers, 3, kMaxRows * 72] for rank 0's 40 attention layers
    const size_t layer_peer_stride = 3u * sh::kMaxRows * sh::kPayloadFloatsPerRow;
    Buf<float> d_peer_bank(static_cast<size_t>(kLayers) * layer_peer_stride);
    Buf<float> d_pre(sh::kMaxRows * 4), d_post(sh::kMaxRows * 4), d_comb(sh::kMaxRows * 16);
    Buf<float> d_out(static_cast<size_t>(kSub) * sh::kMaxRows * 24);

    auto prep_peer_shards = [&](int m) {
        ring.reset(500ull);
        const size_t byte_off    = mhc_shard_payload_byte_off(m, qkv_row_u16);
        const size_t total_elems = static_cast<size_t>(m) * (qkv_row_u16 + sh::kPayloadU16PerRow);
        const size_t pay_floats  = static_cast<size_t>(m) * sh::kPayloadFloatsPerRow;
        const size_t pay_bytes   = static_cast<size_t>(m) * sh::kPayloadBytesPerRow;
        uint64_t cur_seq = ring.init_seq;
        for (int L = 0; L < kLayers; ++L) {
            ++cur_seq;
            const uint32_t sidx = ds41::comm::ring_slot_index(cur_seq, ring.init_seq);
            const float* w_attn = d_bank.p + static_cast<size_t>(2 * L + 0) * kWsize;
            float* dst_L = d_peer_bank.p + static_cast<size_t>(L) * layer_peer_stride;
            for (int p = 0; p < 3; ++p) {
                const int src_r = ds41::comm::ring_peer_rank(0, p);
                rt_mhc_shard_split30_dmr_kernel<<<dim3(sh::kShardGridX, 1, sh::kShardGridZ), 128>>>(
                    d_h4.p, w_attn, d_split.p, d_grp_ctr.p, m, kHiddenSize, src_r,
                    ring.d_ctrl[src_r].p, ring.d_ds[src_r].p, ring.d_ws[src_r].p, byte_off,
                    static_cast<uint32_t>(sh::kShardCtas), static_cast<uint64_t>(total_elems), 0u,
                    d_seq_out.p + src_r);
                fake_rdma_deliver_and_credit_kernel<<<1, 32>>>(
                    ring.d_ctrl[src_r].p, ring.d_ds[src_r].p, d_seq_out.p + src_r, nullptr, 0u, 0u);
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            for (int p = 0; p < 3; ++p) {
                const int src_r = ds41::comm::ring_peer_rank(0, p);
                CHECK_CUDA(cudaMemcpy(dst_L + static_cast<size_t>(p) * pay_floats,
                                      ring.tx_ptr[src_r][sidx] + byte_off,
                                      pay_bytes, cudaMemcpyDeviceToDevice));
            }
        }
    };

    auto measure_arm = [&](Arm arm, int m, unsigned long long ar_wait_ns, unsigned long long w1w3_ns,
                           std::vector<float>* out_dump) -> float {
        const bool use_node_prio = (arm == Arm::PrioOnly || arm == Arm::RcAttnShardedPrio || arm == Arm::OracleNoMhc);
        const bool shard_attn    = (arm == Arm::AttnShardedNoPrio || arm == Arm::RcAttnShardedPrio);
        const auto sp = mhc_behind_ar::resolve_stream_priorities(least_prio, greatest_prio, use_node_prio, /*mhc_low=*/false);
        const size_t byte_off    = mhc_shard_payload_byte_off(m, qkv_row_u16);
        const size_t total_elems = static_cast<size_t>(m) * (qkv_row_u16 + sh::kPayloadU16PerRow);
        const size_t pay_floats  = static_cast<size_t>(m) * sh::kPayloadFloatsPerRow;

        ring.reset(600ull);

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
            const float* peers_L = d_peer_bank.p + static_cast<size_t>(L) * layer_peer_stride;

            // --- ATTENTION SUBLAYER ---
            if (arm != Arm::OracleNoMhc && shard_attn) {
                CHECK_CUDA(cudaEventRecord(ev_fork, s_main));
                CHECK_CUDA(cudaStreamWaitEvent(s_mhc, ev_fork, 0));
                rt_mhc_shard_split30_dmr_kernel<<<dim3(sh::kShardGridX, 1, sh::kShardGridZ), 128, 0, s_mhc>>>(
                    d_h4.p, w_attn, d_split.p, d_grp_ctr.p, m, kHiddenSize, 0,
                    ring.d_ctrl[0].p, ring.d_ds[0].p, ring.d_ws[0].p, byte_off,
                    static_cast<uint32_t>(sh::kShardCtas), static_cast<uint64_t>(total_elems), 0u,
                    d_seq_out.p + 0);
                CHECK_CUDA(cudaEventRecord(ev_tx, s_mhc));
            }
            // Q_A + KV (56 CTAs, 2.29 MB)
            run_bw(56, 2359296u);
            if (arm != Arm::OracleNoMhc && shard_attn) {
                CHECK_CUDA(cudaStreamWaitEvent(s_main, ev_tx, 0));
                fake_rdma_deliver_and_credit_kernel<<<1, 128, 0, s_main>>>(
                    ring.d_ctrl[0].p, ring.d_ds[0].p, d_seq_out.p + 0, peers_L, byte_off, pay_floats);
            }
            // q_ag wire wait (6 us)
            hold_ns_kernel<<<1, 32, 0, s_main>>>(6000ull);
            if (arm != Arm::OracleNoMhc && shard_attn) {
                CHECK_CUDA(cudaEventRecord(ev_fork, s_main));
                CHECK_CUDA(cudaStreamWaitEvent(s_mhc, ev_fork, 0));
                rt_mhc_shard_dmr_rx_sinkhorn_kernel<<<1, 128, 0, s_mhc>>>(
                    ring.d_ds[0].p, d_seq_out.p + 0, byte_off, m, d_rsqrt.p,
                    d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
                    d_pre.p, d_post.p, d_comb.p);
                CHECK_CUDA(cudaEventRecord(ev_ja, s_mhc));
            }
            // q_norms + wq_b (10.49 MB)
            run_bw(256, 10485760u);
            // Attention core + 2 MiB W3 L2PF on s_aux_ + unsharded attn mHC (if !shard_attn)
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

            // --- FFN SUBLAYER (stock unsharded DS41_MHC_SIDE_STREAM=1) ---
            if (arm != Arm::OracleNoMhc) {
                CHECK_CUDA(cudaEventRecord(ev_fork, s_main));
                CHECK_CUDA(cudaStreamWaitEvent(s_mhc, ev_fork, 0));
                rt_mhc_project_hilo_tc_split40_kernel<1, true, true><<<dim3(3, 1, 40), 128, 0, s_mhc>>>(
                    d_h4.p, w_ffn, d_split.p, m, kHiddenSize, d_arrive.p, d_rsqrt.p,
                    d_scale.p, pack::DTYPE_F32, d_bias.p, pack::DTYPE_F32,
                    d_pre.p, d_post.p, d_comb.p);
                CHECK_CUDA(cudaEventRecord(ev_jf, s_mhc));
            }
            run_bw(192, 10014720u);
            const size_t moe_leg_bytes = static_cast<size_t>(w1w3_ns) * 220ull;
            run_bw(96, moe_leg_bytes);
            run_bw(96, moe_leg_bytes);
            if (arm != Arm::OracleNoMhc) CHECK_CUDA(cudaStreamWaitEvent(s_main, ev_jf, 0));
            hold_ns_kernel<<<1, 32, 0, s_main>>>(ar_wait_ns);
            copy_outputs_kernel<<<1, 128, 0, s_main>>>(d_pre.p, d_post.p, d_comb.p, m,
                                                       d_out.p + static_cast<size_t>(2 * L + 1) * sh::kMaxRows * 24);
        }
        CHECK_CUDA(cudaEventRecord(ev_aux, s_aux));
        CHECK_CUDA(cudaStreamWaitEvent(s_main, ev_aux, 0));

        CHECK_CUDA(cudaStreamEndCapture(s_main, &g));
        cudaGraphExec_t exec{};
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
        const unsigned long long flags = use_node_prio
            ? static_cast<unsigned long long>(cudaGraphInstantiateFlagUseNodePriority) : 0ull;
        CHECK_CUDA(cudaGraphInstantiate(&exec, g, flags));
#else
        CHECK_CUDA(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
#endif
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
        Arm::V080Base, Arm::PrioOnly, Arm::AttnShardedNoPrio, Arm::RcAttnShardedPrio, Arm::OracleNoMhc
    };
    constexpr int kNumArms = static_cast<int>(sizeof(arms) / sizeof(arms[0]));
    for (const auto& c : cases) {
        prep_peer_shards(c.m);
        std::printf("\nM=%d (ar_wait=%llu us, w1w3=%llu us/L):\n", c.m, c.ar_ns / 1000ull, c.w1w3_ns / 1000ull);
        std::vector<float> ref_out;
        float fwd[kNumArms] = {};
        float rev[kNumArms] = {};

        for (int i = 0; i < kNumArms; ++i) {
            std::vector<float> dump;
            fwd[i] = measure_arm(arms[i], c.m, c.ar_ns, c.w1w3_ns,
                                 (arms[i] == Arm::OracleNoMhc) ? nullptr : &dump);
            if (i == 0) {
                ref_out = std::move(dump);
            } else if (arms[i] != Arm::OracleNoMhc) {
                for (int sub = 0; sub < kSub; ++sub) {
                    const size_t base_off = static_cast<size_t>(sub) * sh::kMaxRows * 24;
                    const size_t n = static_cast<size_t>(c.m) * 24;
                    std::vector<float> r_sl(ref_out.begin() + base_off, ref_out.begin() + base_off + n);
                    std::vector<float> g_sl(dump.begin() + base_off, dump.begin() + base_off + n);
                    if (!compare_bits(r_sl, g_sl, arm_name(arms[i]))) std::exit(1);
                }
            }
        }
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
    Buf<__nv_bfloat16> d_h4(kTestMaxM * kWidth);
    Buf<float> d_bank(static_cast<size_t>(kSub) * kWsize);
    Buf<float> d_rsqrt(kTestMaxM), d_scale(3), d_bias(24);

    std::mt19937 rng(20261220u);
    std::vector<__nv_bfloat16> h_h4(kTestMaxM * kWidth);
    for (auto& v : h_h4) v = __float2bfloat16((int(rng() % 8192) - 4096) / 4096.0f);
    CHECK_CUDA(cudaMemcpy(d_h4.p, h_h4.data(), h_h4.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::vector<float> h_w(kWsize);
    for (int s = 0; s < kSub; ++s) {
        for (auto& v : h_w) v = (int(rng() % 65536) - 32768) / 777777.0f;
        CHECK_CUDA(cudaMemcpy(d_bank.p + static_cast<size_t>(s) * kWsize, h_w.data(),
                              h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    std::vector<float> h_rsq(kTestMaxM);
    for (int i = 0; i < kTestMaxM; ++i) h_rsq[i] = 0.015f + 0.001f * i;
    const float h_sc[3] = {0.25f, 0.30f, 0.20f};
    std::vector<float> h_bs(24);
    for (int i = 0; i < 24; ++i) h_bs[i] = -0.1f + 0.01f * i;
    CHECK_CUDA(cudaMemcpy(d_rsqrt.p, h_rsq.data(), h_rsq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_scale.p, h_sc, sizeof(h_sc), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bias.p, h_bs.data(), h_bs.size() * sizeof(float), cudaMemcpyHostToDevice));

    run_gate1_bit_exact(d_h4, d_bank, d_rsqrt, d_scale, d_bias);
    run_gate1b_three_ranks(d_h4, d_bank, d_rsqrt, d_scale, d_bias);
    run_gate2_dmr_transport(d_h4, d_bank, d_rsqrt, d_scale, d_bias);
    run_gate3_40l_benchmark(d_h4, d_bank, d_rsqrt, d_scale, d_bias);
    return 0;
}
