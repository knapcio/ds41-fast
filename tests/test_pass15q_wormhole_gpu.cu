// ============================================================================
// tests/test_pass15q_wormhole_gpu.cu — Pass 15Q Live GB10 (sm_121a) + Grace C2C
//   4-Rank Direct-MR Loopback, 0-ULP Parity, 200-Step CUDA Graph Capture/Replay,
//   and Wave-Overlap Latency Verification Suite
//
// Build on spark-02 (CUDA 13+ sm_121a):
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude \
//     -DDS41_CUDA_MALLOC_SLAB=1 -DDS41_USE_CUDART=1 \
//     tests/test_pass15q_wormhole_gpu.cu src/gpu_direct_ring.cpp -lcuda -lpthread \
//     -o build/test_pass15q_wormhole_gpu
// ============================================================================

#include "ds41_config.h"
#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_wormhole_roce.cuh"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#define CHECK_CUDA(expr)                                                          \
    do {                                                                          \
        cudaError_t _e = (expr);                                                  \
        if (_e != cudaSuccess) {                                                  \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,     \
                         cudaGetErrorString(_e));                                 \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

#define CHECK(cond, ...)                                                          \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);             \
            std::fprintf(stderr, __VA_ARGS__);                                    \
            std::fprintf(stderr, "\n");                                           \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

namespace {

using namespace ds41;
using namespace ds41::comm;
using namespace ds41::wormhole;

constexpr int kH      = kHiddenSize;      // 5120
constexpr int kI      = kMoeInterPerRank; // 576
constexpr int kISh    = 1536;             // Shared expert intermediate
constexpr int kWobK   = 2048;             // wo_b K per rank
constexpr int kKBlks  = kI / 32;          // 18
constexpr int kW2RowB = kI / 2;           // 288
constexpr int kSMs    = 48;

inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline uint16_t float_to_bf16_rn_host(float f) noexcept {
    uint32_t u = f32_bits(f);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float ref_sum4_f32(float r0, float r1, float r2, float r3) noexcept {
    return (r0 + r1) + (r2 + r3);
}

// ============================================================================
// In-Process Direct-MR 4-Rank Loopback Fabric over Real CU_MEM_HOST_NUMA Slabs
//   Mirrors live ConnectX-7 RC RDMA_WRITE + strictly-ordered 8B inline flag!
//   Optional simulated wire delay lets us measure true wave-0..3 overlap!
// ============================================================================
class GpuDirectMrLoopbackFabric {
public:
    void attach_rank(int rank, uint8_t* slab_host_ptr, size_t slab_bytes) {
        slab_ptrs_[rank]  = slab_host_ptr;
        slab_bytes_[rank] = slab_bytes;
    }

    void set_simulated_wire_delay_us(uint32_t delay_us) noexcept {
        wire_delay_us_.store(delay_us, std::memory_order_release);
    }

    bool post_write_with_flag(
        int src_rank, int dst_rank, uint32_t rail,
        size_t local_data_off, size_t remote_data_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        if (src_rank < 0 || src_rank >= 4 || dst_rank < 0 || dst_rank >= 4 || src_rank == dst_rank || rail >= 2u) {
            return false;
        }
        uint8_t* src_slab = slab_ptrs_[src_rank];
        uint8_t* dst_slab = slab_ptrs_[dst_rank];
        if (!src_slab || !dst_slab) return false;
        if (local_data_off + data_bytes > slab_bytes_[src_rank] ||
            remote_data_off + data_bytes > slab_bytes_[dst_rank] ||
            remote_flag_off + sizeof(uint64_t) > slab_bytes_[dst_rank]) {
            return false;
        }
        const uint32_t delay = wire_delay_us_.load(std::memory_order_acquire);
        if (delay > 0u && data_bytes > 0u) {
            const auto t_end = std::chrono::steady_clock::now() + std::chrono::microseconds(delay);
            while (std::chrono::steady_clock::now() < t_end) {
                ring_cpu_pause();
            }
        }
        if (data_bytes > 0u) {
            std::memcpy(dst_slab + remote_data_off, src_slab + local_data_off, data_bytes);
        }
        // Grace-to-GB10 coherence fence before releasing 8-byte RDMA flag
        ring_host_to_gpu_dma_fence();
        auto* flag_ptr = reinterpret_cast<uint64_t*>(dst_slab + remote_flag_off);
        ring_host_store_release(flag_ptr, flag_val);

        const int pidx = ring_peer_index(src_rank, dst_rank);
        std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][pidx][rail]);
        cq_[src_rank][pidx][rail].push_back(wr_id);
        return true;
    }

    int poll_send_cq(int src_rank, int dst_rank, uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
        const int pidx = ring_peer_index(src_rank, dst_rank);
        std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][pidx][rail]);
        auto& q = cq_[src_rank][pidx][rail];
        int n = 0;
        while (n < max_cqes && !q.empty()) {
            wr_ids_out[n++] = q.front();
            q.erase(q.begin());
        }
        return n;
    }

private:
    uint8_t* slab_ptrs_[4]{nullptr, nullptr, nullptr, nullptr};
    size_t   slab_bytes_[4]{0u, 0u, 0u, 0u};
    std::atomic<uint32_t> wire_delay_us_{0u};
    std::mutex cq_mtx_[4][3][2];
    std::vector<uint64_t> cq_[4][3][2];
};

class MockGpuDirectMrLink {
public:
    MockGpuDirectMrLink(GpuDirectMrLoopbackFabric& fabric, int self_rank, int peer_rank, size_t cap_bytes)
        : fabric_(fabric), self_rank_(self_rank), peer_rank_(peer_rank), cap_bytes_(cap_bytes) {}

    uint8_t* direct_wire_send_ptr() noexcept { return nullptr; }
    uint8_t* direct_wire_recv_ptr() noexcept { return nullptr; }
    size_t   direct_wire_capacity_bytes() const noexcept { return cap_bytes_; }
    size_t   stripe_threshold_bytes() const noexcept { return kGpuDirectRingRsbalMinBytes; }
    bool     post_exchange_full_duplex(size_t, uint32_t, bool) { return false; }
    bool     wait_exchange_full_duplex() { return false; }
    bool     direct_slab_ready() const noexcept { return true; }

    bool post_direct_write_with_flag(
        uint32_t rail, size_t local_data_off, size_t remote_data_off,
        size_t data_bytes, size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        return fabric_.post_write_with_flag(
            self_rank_, peer_rank_, rail, local_data_off, remote_data_off,
            data_bytes, remote_flag_off, flag_val, wr_id);
    }
    int poll_direct_send_cq(uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
        return fabric_.poll_send_cq(self_rank_, peer_rank_, rail, wr_ids_out, max_cqes);
    }

private:
    GpuDirectMrLoopbackFabric& fabric_;
    int self_rank_ = 0;
    int peer_rank_ = 0;
    size_t cap_bytes_ = 0;
};

struct LiveRing4Cluster {
    static constexpr size_t kTxCap  = 4u * 1024u * 1024u;
    static constexpr size_t kRxCap  = 4u * 1024u * 1024u;
    static constexpr size_t kAuxCap = 2u * 1024u * 1024u;

    GpuDirectMrLoopbackFabric fabric;
    std::array<GpuDirectRingAllocator, 4> allocs;
    std::array<std::array<std::unique_ptr<MockGpuDirectMrLink>, 3>, 4> links;
    std::array<RdmaDirect4MeshT<MockGpuDirectMrLink>, 4> meshes;
    std::array<GpuDirectRingProxy, 4> proxies;
    std::array<cudaStream_t, 4> streams{};
    std::array<cudaStream_t, 4> aux_streams{};
    std::array<WormholeSharedWaveSync*, 4> d_wave_sync{};

    void init() {
        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
            CHECK_CUDA(cudaStreamCreateWithFlags(&aux_streams[r], cudaStreamNonBlocking));
            CHECK_CUDA(cudaMalloc(&d_wave_sync[r], sizeof(WormholeSharedWaveSync)));
            CHECK_CUDA(cudaMemset(d_wave_sync[r], 0, sizeof(WormholeSharedWaveSync)));

            GpuDirectRingSlabConfig scfg{};
            scfg.rank                      = r;
            scfg.world_size                = 4;
            scfg.slot_tx_bytes             = kTxCap;
            scfg.slot_rx_bytes             = kRxCap;
            scfg.slot_aux_bytes            = kAuxCap;
            scfg.prefer_cu_mem_host_numa   = true;
            scfg.allow_cuda_mapped_fallback = true;
            scfg.allow_posix_fallback      = false;
            CHECK(allocs[r].allocate_ring_slab(scfg), "allocate_ring_slab failed rank=%d", r);
            CHECK(allocs[r].control_dev() != nullptr && allocs[r].dev_state() != nullptr,
                  "missing dev pointers rank=%d", r);
            fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        }
        for (int r = 1; r < 4; ++r) {
            CHECK(allocs[r].layout_checksum() == allocs[0].layout_checksum(),
                  "layout_checksum mismatch rank=%d", r);
        }
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                links[r][k] = std::make_unique<MockGpuDirectMrLink>(fabric, r, ring_peer_rank(r, k), kTxCap);
            }
            CHECK(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()),
                  "mesh init failed rank=%d", r);
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank             = r;
            pcfg.world_size       = 4;
            pcfg.rsbal_enabled    = true;
            pcfg.enable_direct_mr = true;
            pcfg.pin_cpu          = -1; // let OS spread 4 loopback proxies cleanly across Grace cores
            CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg),
                  "proxy start failed rank=%d", r);
            CHECK(proxies[r].direct_mr_active(), "direct_mr not active rank=%d", r);
            CHECK(allocs[r].sync_dev_state(), "sync_dev_state failed rank=%d", r);
        }
        std::printf("[INFO] LiveRing4Cluster ready: backend=%s slab=%.2f MiB/rank direct_mr=ON\n",
                    GpuDirectRingAllocator::backend_name(allocs[0].backend()),
                    static_cast<double>(allocs[0].slab_bytes()) / (1024.0 * 1024.0));
    }

    void sync_all_streams() {
        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaStreamSynchronize(streams[r]));
            CHECK_CUDA(cudaStreamSynchronize(aux_streams[r]));
        }
    }

    void verify_healthy_and_drained(const char* ctx = "") {
        for (int r = 0; r < 4; ++r) {
            const uint32_t flt = ring_host_load_acquire_u32(&allocs[r].control_host()->fault);
            if (flt != 0u) {
                auto* c = allocs[r].control_host();
                const auto& s = c->slots[ring_slot_index(c->gpu_seq_counter, c->initial_seq)];
                WormholeSharedWaveSync h_ws{};
                (void)cudaMemcpy(&h_ws, d_wave_sync[r], sizeof(h_ws), cudaMemcpyDeviceToHost);
                std::fprintf(stderr,
                    "[DIAG %s] rank=%d fault=%u seq=%llu status=%u op=%u M=%u g_rdy=%llu "
                    "gw=[%llu,%llu,%llu,%llu] wob_done=[%u,%u,%u,%u] "
                    "rx0=[%llu,%llu,%llu,%llu] rx1=[%llu,%llu,%llu,%llu] rx2=[%llu,%llu,%llu,%llu]\n",
                    ctx, r, flt, (unsigned long long)c->gpu_seq_counter, s.status, (unsigned)s.op, s.reserved0,
                    (unsigned long long)s.gpu_ready_seq,
                    (unsigned long long)s.gpu_wave_ready_seq[0].seq,
                    (unsigned long long)s.gpu_wave_ready_seq[1].seq,
                    (unsigned long long)s.gpu_wave_ready_seq[2].seq,
                    (unsigned long long)s.gpu_wave_ready_seq[3].seq,
                    h_ws.wob_wave_done[0], h_ws.wob_wave_done[1], h_ws.wob_wave_done[2], h_ws.wob_wave_done[3],
                    (unsigned long long)s.peer_wave_rx_flag[0][0][0].seq,
                    (unsigned long long)s.peer_wave_rx_flag[0][1][0].seq,
                    (unsigned long long)s.peer_wave_rx_flag[0][2][0].seq,
                    (unsigned long long)s.peer_wave_rx_flag[0][3][0].seq,
                    (unsigned long long)s.peer_wave_rx_flag[1][0][0].seq,
                    (unsigned long long)s.peer_wave_rx_flag[1][1][0].seq,
                    (unsigned long long)s.peer_wave_rx_flag[1][2][0].seq,
                    (unsigned long long)s.peer_wave_rx_flag[1][3][0].seq,
                    (unsigned long long)s.peer_wave_rx_flag[2][0][0].seq,
                    (unsigned long long)s.peer_wave_rx_flag[2][1][0].seq,
                    (unsigned long long)s.peer_wave_rx_flag[2][2][0].seq,
                    (unsigned long long)s.peer_wave_rx_flag[2][3][0].seq);
                GpuRingDevState hds{};
                (void)cudaMemcpy(&hds, allocs[r].dev_state(), sizeof(hds), cudaMemcpyDeviceToHost);
                std::fprintf(stderr,
                    "[DIAG_DS] rank=%d dmr=%u rsbal=%u minb=%llu sop0=%u sM0=%u act_seq=%llu act_s=%u f_c=%u rx_r1=[%llu,%llu,%llu]\n",
                    r, hds.direct_mr_enabled, hds.rsbal_enabled, (unsigned long long)hds.rsbal_min_bytes,
                    hds.slot_op[0], hds.slot_M[0], (unsigned long long)hds.active_seq, hds.active_slot_idx, hds.fault_cached,
                    (unsigned long long)s.peer_wave_rx_flag[0][0][1].seq,
                    (unsigned long long)s.peer_wave_rx_flag[1][0][1].seq,
                    (unsigned long long)s.peer_wave_rx_flag[2][0][1].seq);
            }
            CHECK(proxies[r].wait_direct_sends_drained(), "drain failed rank=%d ctx=%s", r, ctx);
            const auto st = proxies[r].stats();
            CHECK(st.fault_count == 0u, "rank=%d fault_count=%llu ctx=%s", r, (unsigned long long)st.fault_count, ctx);
            CHECK(ring_host_load_acquire_u32(&allocs[r].control_host()->fault) == 0u,
                  "rank=%d ctrl->fault=%u ctx=%s", r, allocs[r].control_host()->fault, ctx);
            CHECK(st.direct_sends_posted == st.direct_cqes_reaped,
                  "rank=%d CQE mismatch posted=%llu reaped=%llu ctx=%s", r,
                  (unsigned long long)st.direct_sends_posted,
                  (unsigned long long)st.direct_cqes_reaped, ctx);
        }
    }

    void destroy() {
        sync_all_streams();
        for (int r = 0; r < 4; ++r) {
            proxies[r].stop();
            allocs[r].release();
            if (d_wave_sync[r]) cudaFree(d_wave_sync[r]);
            if (streams[r]) cudaStreamDestroy(streams[r]);
            if (aux_streams[r]) cudaStreamDestroy(aux_streams[r]);
        }
    }
};

__global__ void reset_u32_kernel(uint32_t* ptr) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *ptr = 0u;
}

__global__ void record_globaltimer_kernel(int64_t* out_ns) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *out_ns = ds41::wormhole::detail::wh_globaltimer_ns();
    }
}

// ============================================================================
// Synthetic MXFP8 / MXFP4 Fixture Helpers
// ============================================================================
void fill_random_mxfp8(std::vector<uint8_t>& w, std::vector<uint8_t>& s, uint32_t seed) {
    std::mt19937 rng(seed);
    for (size_t i = 0; i < w.size(); ++i) {
        // Valid non-NaN E4M3 codes (0x00..0x7E, sign bit random)
        uint8_t mag = static_cast<uint8_t>(rng() % 0x7Eu);
        uint8_t sgn = static_cast<uint8_t>((rng() & 1u) << 7);
        w[i] = static_cast<uint8_t>(sgn | mag);
    }
    for (size_t i = 0; i < s.size(); ++i) {
        s[i] = static_cast<uint8_t>(120u + (rng() % 11u)); // moderate UE8M0 scales (no Inf/NaN)
    }
}

// ============================================================================
// Test 1: `launch_wo_b_p12` + Unified Wormhole 4-Wave RoCE across M=1..192
// ============================================================================
void test_wob_p12_wormhole_exact(LiveRing4Cluster& cl) {
    constexpr int kMaxM = kWormholeHighMMaxM; // 192
    std::array<uint8_t*, 4> d_mid_fp8{}, d_mid_sc{}, d_w_fp8{}, d_w_sc{};
    std::array<float*, 4>   d_ref_local{}, d_wh_out{};

    for (int r = 0; r < 4; ++r) {
        std::vector<uint8_t> h_a(static_cast<size_t>(kMaxM) * kWobK);
        std::vector<uint8_t> h_as(static_cast<size_t>(kMaxM) * (kWobK / 32));
        std::vector<uint8_t> h_w(static_cast<size_t>(kH) * kWobK);
        std::vector<uint8_t> h_ws(static_cast<size_t>(kH) * (kWobK / 32));
        fill_random_mxfp8(h_a, h_as, 1000u + static_cast<uint32_t>(r));
        fill_random_mxfp8(h_w, h_ws, 2000u + static_cast<uint32_t>(r));

        CHECK_CUDA(cudaMalloc(&d_mid_fp8[r], h_a.size()));
        CHECK_CUDA(cudaMalloc(&d_mid_sc[r], h_as.size()));
        CHECK_CUDA(cudaMalloc(&d_w_fp8[r], h_w.size()));
        CHECK_CUDA(cudaMalloc(&d_w_sc[r], h_ws.size()));
        CHECK_CUDA(cudaMalloc(&d_ref_local[r], static_cast<size_t>(kMaxM) * kH * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_wh_out[r], static_cast<size_t>(kMaxM) * kH * sizeof(float)));

        CHECK_CUDA(cudaMemcpy(d_mid_fp8[r], h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_mid_sc[r], h_as.data(), h_as.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_w_fp8[r], h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_w_sc[r], h_ws.data(), h_ws.size(), cudaMemcpyHostToDevice));
    }

    std::array<std::vector<float>, 4> h_prev;
    for (int M : {1, 6, 8, 12, 24, 48, 64, 96, 128, 160, 192}) {
        const bool high_m = (M > kRingWormholeLowMMaxM);
        const GpuDirectRingOp op = high_m
            ? GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16
            : GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR;
        const WormholeTxLayout layout = high_m
            ? WormholeTxLayout::WAVE_SUBQ_MAJOR
            : WormholeTxLayout::WAVE_MAJOR;

        // 1. Reference local wo_b_p12 (without Wormhole sink)
        for (int r = 0; r < 4; ++r) {
            ds41::decode_fused::launch_wo_b_p12(
                d_mid_fp8[r], d_mid_sc[r], d_w_fp8[r], d_w_sc[r],
                d_ref_local[r], M, kH, kWobK, 0, kWobK, cl.streams[r]);
        }
        cl.sync_all_streams();

        std::array<std::vector<float>, 4> h_ref;
        for (int r = 0; r < 4; ++r) {
            h_ref[r].resize(static_cast<size_t>(M) * kH);
            CHECK_CUDA(cudaMemcpy(h_ref[r].data(), d_ref_local[r],
                                  h_ref[r].size() * sizeof(float), cudaMemcpyDeviceToHost));
        }

        // BINV: the first rows keep their bits at every larger M.
        for (int r = 0; r < 4; ++r) {
            const size_t n = std::min(h_prev[r].size(), h_ref[r].size());
            CHECK(n == 0u || std::memcmp(h_prev[r].data(), h_ref[r].data(), n * sizeof(float)) == 0,
                  "wo_b rows differ from the previous batch size, rank=%d M=%d", r, M);
            h_prev[r] = h_ref[r];
        }

        // 2. Live 4-rank Wormhole wo_b_p12 -> Direct-MR 4-wave proxy -> GPU wait & unpack
        //    (Two-phase stream submit avoids single-GPU workqueue false serialization on 1 physical GPU;
        //     Test 4 & Test 5 exercise full unsplit Rank-0 GPU graphs against 3 live peer threads!)
        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaMemsetAsync(d_wh_out[r], 0, static_cast<size_t>(M) * kH * sizeof(float), cl.streams[r]));
            launch_ring_wormhole_begin_op(
                cl.allocs[r].control_dev(), cl.allocs[r].dev_state(),
                op, M, kRingFlagDefault, cl.streams[r], /*use_pdl=*/false);

            WormholeEpilogueSink sink{};
            sink.ring_ctrl = cl.allocs[r].control_dev();
            sink.ring_ds   = cl.allocs[r].dev_state();
            sink.wave_sync = cl.d_wave_sync[r];
            sink.tx_layout = layout;

            ds41::decode_fused::launch_wo_b_p12(
                d_mid_fp8[r], d_mid_sc[r], d_w_fp8[r], d_w_sc[r],
                d_wh_out[r], M, kH, kWobK, 0, kWobK, cl.streams[r], -1, sink);
        }
        for (int r = 0; r < 4; ++r) {
            launch_ring_wormhole_wait_and_unpack(
                cl.allocs[r].control_dev(), cl.allocs[r].dev_state(),
                /*out_bf16=*/nullptr, d_wh_out[r], M, cl.streams[r], 0ull,
                /*use_pdl=*/(M <= 16));
        }
        cl.sync_all_streams();
        cl.verify_healthy_and_drained("Test1");

        // 3. Bit-exact 0-ULP verification on ALL 4 ranks!
        std::vector<float> h_got(static_cast<size_t>(M) * kH);
        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaMemcpy(h_got.data(), d_wh_out[r],
                                  h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_got.size(); ++i) {
                const float ref_f32 = ref_sum4_f32(h_ref[0][i], h_ref[1][i], h_ref[2][i], h_ref[3][i]);
                if (!high_m) {
                    CHECK(f32_bits(h_got[i]) == f32_bits(ref_f32),
                          "wo_b Low-M bit diff rank=%d M=%d idx=%zu got=0x%08x ref=0x%08x",
                          r, M, i, f32_bits(h_got[i]), f32_bits(ref_f32));
                } else {
                    const uint16_t exp_bf16 = float_to_bf16_rn_host(ref_f32);
                    const uint32_t exp_f32_bits = static_cast<uint32_t>(exp_bf16) << 16;
                    CHECK(f32_bits(h_got[i]) == exp_f32_bits,
                          "wo_b High-M bit diff rank=%d M=%d idx=%zu got=0x%08x ref=0x%08x",
                          r, M, i, f32_bits(h_got[i]), exp_f32_bits);
                }
            }
        }
    }

    for (int r = 0; r < 4; ++r) {
        cudaFree(d_mid_fp8[r]); cudaFree(d_mid_sc[r]);
        cudaFree(d_w_fp8[r]);   cudaFree(d_w_sc[r]);
        cudaFree(d_ref_local[r]); cudaFree(d_wh_out[r]);
    }
    std::printf("[PASS] Test 1: launch_wo_b_p12 + Unified Wormhole 4-Wave RoCE (M=1,6,8 Low-M + M=12..192 High-M: 0 BIT DIFFS across all 4 ranks!)\n");
}

// ============================================================================
// Test 2: Wave-Ordered `shared_w2` on `aux_stream` + `launch_decode_w2_wormhole_p15o`
//         + Unified Wormhole 4-Wave RoCE across M=1..192
// ============================================================================
struct SyntheticMoeW2Fixture {
    static constexpr int kNumExp = 64; // 64 experts -> covers all M=1..192 Top-6 routing cleanly
    static constexpr int kMaxM   = kWormholeHighMMaxM; // 192

    uint8_t*  d_w2_blob = nullptr;
    uint8_t*  d_s2_blob = nullptr;
    uint32_t* d_s2_offs = nullptr;
    uint8_t**  d_w2_ptrs = nullptr;
    uint8_t**  d_s2_ptrs = nullptr;
    uint32_t** d_s2_offs_ptrs = nullptr;

    uint8_t* d_sh_a_fp8 = nullptr;
    uint8_t* d_sh_a_sc  = nullptr;
    uint8_t* d_sh_w_fp8 = nullptr;
    uint8_t* d_sh_w_sc  = nullptr;
    float*   d_sh_out   = nullptr;

    int32_t* d_expert_offs = nullptr;
    int32_t* d_active_exp  = nullptr;
    int32_t* d_num_active  = nullptr;
    int32_t* d_expert_rows = nullptr;
    uint8_t* d_pair_slot   = nullptr;
    uint8_t* d_moe_act_fp8 = nullptr;
    uint8_t* d_moe_act_sc  = nullptr;

    uint32_t* d_ticket   = nullptr;
    uint32_t* d_work_ctr = nullptr;
    float*    d_moe_scratch = nullptr;
    float*    d_ref_out  = nullptr;
    float*    d_wh_out   = nullptr;

    void init(uint32_t seed) {
        std::mt19937 rng(seed);
        // Build hybrid-scale table
        std::vector<uint8_t> s2_tpl;
        std::vector<uint32_t> o2_tpl(kH, 0u);
        for (int r = 0; r < kH; ++r) {
            o2_tpl[r] = static_cast<uint32_t>(s2_tpl.size());
            const int pct = static_cast<int>(rng() % 100u);
            if (pct < 80) {
                s2_tpl.push_back(1u);
                s2_tpl.push_back(static_cast<uint8_t>(122 + (rng() % 8u)));
                for (int b = 0; b < (kKBlks + 7) / 8; ++b) s2_tpl.push_back(static_cast<uint8_t>(rng() & 0xFFu));
            } else if (pct < 98) {
                s2_tpl.push_back(2u);
                s2_tpl.push_back(static_cast<uint8_t>(121 + (rng() % 8u)));
                for (int b = 0; b < (kKBlks + 3) / 4; ++b) s2_tpl.push_back(static_cast<uint8_t>(rng() & 0xFFu));
            } else {
                s2_tpl.push_back(0u);
                for (int k = 0; k < kKBlks; ++k) s2_tpl.push_back(static_cast<uint8_t>(120 + (rng() % 10u)));
            }
        }
        while ((s2_tpl.size() & 15u) != 0u) s2_tpl.push_back(0u);

        const size_t w2_per_exp = static_cast<size_t>(kH) * kW2RowB;
        const size_t s2_per_exp = s2_tpl.size();
        CHECK_CUDA(cudaMalloc(&d_w2_blob, static_cast<size_t>(kNumExp) * w2_per_exp));
        CHECK_CUDA(cudaMalloc(&d_s2_blob, static_cast<size_t>(kNumExp) * s2_per_exp));
        CHECK_CUDA(cudaMalloc(&d_s2_offs, static_cast<size_t>(kNumExp) * kH * sizeof(uint32_t)));

        std::vector<uint8_t> h_w2(static_cast<size_t>(kNumExp) * w2_per_exp);
        for (size_t i = 0; i < h_w2.size(); i += 4) {
            uint32_t v = rng();
            std::memcpy(h_w2.data() + i, &v, 4);
        }
        CHECK_CUDA(cudaMemcpy(d_w2_blob, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice));

        std::vector<uint8_t> h_s2(static_cast<size_t>(kNumExp) * s2_per_exp);
        std::vector<uint32_t> h_o2(static_cast<size_t>(kNumExp) * kH);
        for (int e = 0; e < kNumExp; ++e) {
            std::memcpy(h_s2.data() + static_cast<size_t>(e) * s2_per_exp, s2_tpl.data(), s2_per_exp);
            std::memcpy(h_o2.data() + static_cast<size_t>(e) * kH, o2_tpl.data(), kH * sizeof(uint32_t));
        }
        CHECK_CUDA(cudaMemcpy(d_s2_blob, h_s2.data(), h_s2.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2_offs, h_o2.data(), h_o2.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

        std::vector<uint8_t*> h_w2p(kNumExp), h_s2p(kNumExp);
        std::vector<uint32_t*> h_o2p(kNumExp);
        for (int e = 0; e < kNumExp; ++e) {
            h_w2p[e] = d_w2_blob + static_cast<size_t>(e) * w2_per_exp;
            h_s2p[e] = d_s2_blob + static_cast<size_t>(e) * s2_per_exp;
            h_o2p[e] = d_s2_offs + static_cast<size_t>(e) * kH;
        }
        CHECK_CUDA(cudaMalloc(&d_w2_ptrs, kNumExp * sizeof(uint8_t*)));
        CHECK_CUDA(cudaMalloc(&d_s2_ptrs, kNumExp * sizeof(uint8_t*)));
        CHECK_CUDA(cudaMalloc(&d_s2_offs_ptrs, kNumExp * sizeof(uint32_t*)));
        CHECK_CUDA(cudaMemcpy(d_w2_ptrs, h_w2p.data(), kNumExp * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2_ptrs, h_s2p.data(), kNumExp * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2_offs_ptrs, h_o2p.data(), kNumExp * sizeof(uint32_t*), cudaMemcpyHostToDevice));

        // Shared expert MXFP8 activations & weights
        std::vector<uint8_t> sh_a(static_cast<size_t>(kMaxM) * kISh);
        std::vector<uint8_t> sh_as(static_cast<size_t>(kMaxM) * (kISh / 32));
        std::vector<uint8_t> sh_w(static_cast<size_t>(kH) * kISh);
        std::vector<uint8_t> sh_ws(static_cast<size_t>(kH) * (kISh / 32));
        fill_random_mxfp8(sh_a, sh_as, seed + 17u);
        fill_random_mxfp8(sh_w, sh_ws, seed + 31u);
        CHECK_CUDA(cudaMalloc(&d_sh_a_fp8, sh_a.size()));
        CHECK_CUDA(cudaMalloc(&d_sh_a_sc, sh_as.size()));
        CHECK_CUDA(cudaMalloc(&d_sh_w_fp8, sh_w.size()));
        CHECK_CUDA(cudaMalloc(&d_sh_w_sc, sh_ws.size()));
        CHECK_CUDA(cudaMalloc(&d_sh_out, static_cast<size_t>(kMaxM) * kH * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_sh_a_fp8, sh_a.data(), sh_a.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sh_a_sc, sh_as.data(), sh_as.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sh_w_fp8, sh_w.data(), sh_w.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sh_w_sc, sh_ws.data(), sh_ws.size(), cudaMemcpyHostToDevice));

        CHECK_CUDA(cudaMalloc(&d_expert_offs, (kNumExp + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_active_exp, kNumExp * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_num_active, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_expert_rows, static_cast<size_t>(kMaxM) * kTopK * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pair_slot, static_cast<size_t>(kMaxM) * kTopK * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&d_moe_act_fp8, static_cast<size_t>(kMaxM) * kTopK * kI));
        CHECK_CUDA(cudaMalloc(&d_moe_act_sc, static_cast<size_t>(kMaxM) * kTopK * kKBlks));

        CHECK_CUDA(cudaMalloc(&d_ticket, static_cast<size_t>(kMaxM) * (kH / 64) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_ticket, 0, static_cast<size_t>(kMaxM) * (kH / 64) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_work_ctr, 4 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_work_ctr, 0, 4 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_moe_scratch, static_cast<size_t>(kMaxM) * kH * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ref_out, static_cast<size_t>(kMaxM) * kH * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_wh_out, static_cast<size_t>(kMaxM) * kH * sizeof(float)));
    }

    void prepare_routing(int M, uint32_t seed) {
        std::mt19937 rng(seed);
        std::vector<std::vector<std::pair<int32_t, uint8_t>>> exp_buckets(kNumExp);
        for (int tok = 0; tok < M; ++tok) {
            std::vector<int> chosen;
            while (static_cast<int>(chosen.size()) < kTopK) {
                int e = static_cast<int>(rng() % static_cast<uint32_t>(kNumExp));
                if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
                    chosen.push_back(e);
                }
            }
            // Ascending expert IDs guarantee canonical slot 0..5 ordering matches ascending `ei`!
            std::sort(chosen.begin(), chosen.end());
            for (int s = 0; s < kTopK; ++s) {
                exp_buckets[chosen[s]].push_back({tok, static_cast<uint8_t>(s)});
            }
        }

        std::vector<int32_t> active_exp, expert_offs, expert_rows;
        std::vector<uint8_t> pair_slot;
        expert_offs.push_back(0);
        for (int e = 0; e < kNumExp; ++e) {
            if (exp_buckets[e].empty()) continue;
            active_exp.push_back(e);
            for (auto [tok, sl] : exp_buckets[e]) {
                expert_rows.push_back(tok);
                pair_slot.push_back(sl);
            }
            expert_offs.push_back(static_cast<int32_t>(expert_rows.size()));
        }
        const int32_t n_act = static_cast<int32_t>(active_exp.size());
        const size_t n_pairs = expert_rows.size();
        std::vector<uint8_t> act_fp8(n_pairs * kI), act_sc(n_pairs * kKBlks);
        fill_random_mxfp8(act_fp8, act_sc, seed + 99u);

        CHECK_CUDA(cudaMemcpy(d_expert_offs, expert_offs.data(), expert_offs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_active_exp, active_exp.data(), active_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_num_active, &n_act, sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_expert_rows, expert_rows.data(), expert_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pair_slot, pair_slot.data(), pair_slot.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_moe_act_fp8, act_fp8.data(), act_fp8.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_moe_act_sc, act_sc.data(), act_sc.size(), cudaMemcpyHostToDevice));
    }

    void destroy() {
        cudaFree(d_w2_blob); cudaFree(d_s2_blob); cudaFree(d_s2_offs);
        cudaFree(d_w2_ptrs); cudaFree(d_s2_ptrs); cudaFree(d_s2_offs_ptrs);
        cudaFree(d_sh_a_fp8); cudaFree(d_sh_a_sc); cudaFree(d_sh_w_fp8); cudaFree(d_sh_w_sc); cudaFree(d_sh_out);
        cudaFree(d_expert_offs); cudaFree(d_active_exp); cudaFree(d_num_active);
        cudaFree(d_expert_rows); cudaFree(d_pair_slot); cudaFree(d_moe_act_fp8); cudaFree(d_moe_act_sc);
        cudaFree(d_ticket); cudaFree(d_work_ctr); cudaFree(d_moe_scratch);
        cudaFree(d_ref_out); cudaFree(d_wh_out);
    }
};

void test_moe_w2_and_shared_wave_exact(LiveRing4Cluster& cl, std::array<SyntheticMoeW2Fixture, 4>& moe) {
    std::array<cudaEvent_t, 4> ev_sh_done{};
    for (int r = 0; r < 4; ++r) CHECK_CUDA(cudaEventCreateWithFlags(&ev_sh_done[r], cudaEventDisableTiming));

    for (int M : {1, 6, 8, 12, 24, 48, 64, 96, 128, 160, 192}) {
        const bool high_m = (M > kRingWormholeLowMMaxM);
        const GpuDirectRingOp op = high_m
            ? GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16
            : GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR;

        for (int r = 0; r < 4; ++r) {
            moe[r].prepare_routing(M, 5000u + static_cast<uint32_t>(M * 17 + r));
        }

        // 1. Reference serial shared_w2_p12 + launch_decode_w2_fused_combine_p13c
        for (int r = 0; r < 4; ++r) {
            ds41::decode_fused::launch_shared_w2_p12(
                moe[r].d_sh_a_fp8, moe[r].d_sh_a_sc, moe[r].d_sh_w_fp8, moe[r].d_sh_w_sc,
                moe[r].d_sh_out, M, kH, kISh, 0, kISh, cl.streams[r]);
            reset_u32_kernel<<<1, 1, 0, cl.streams[r]>>>(moe[r].d_work_ctr);
            ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                moe[r].d_moe_act_fp8, moe[r].d_moe_act_sc,
                moe[r].d_expert_offs, moe[r].d_active_exp, moe[r].d_num_active,
                moe[r].d_w2_ptrs, moe[r].d_s2_ptrs, moe[r].d_s2_offs_ptrs,
                moe[r].d_expert_rows, moe[r].d_pair_slot, moe[r].d_sh_out,
                moe[r].d_ref_out, moe[r].d_ticket, moe[r].d_work_ctr,
                M, kI, kH, kSMs, cl.streams[r]);
        }
        cl.sync_all_streams();

        std::array<std::vector<float>, 4> h_ref;
        for (int r = 0; r < 4; ++r) {
            h_ref[r].resize(static_cast<size_t>(M) * kH);
            CHECK_CUDA(cudaMemcpy(h_ref[r].data(), moe[r].d_ref_out,
                                  h_ref[r].size() * sizeof(float), cudaMemcpyDeviceToHost));
        }

        // 2. Live 4-rank Wormhole: concurrent wave-ordered shared_w2 on aux_stream + W2 Wormhole on stream!
        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaMemsetAsync(moe[r].d_sh_out, 0, static_cast<size_t>(M) * kH * sizeof(float), cl.aux_streams[r]));
            CHECK_CUDA(cudaMemsetAsync(moe[r].d_wh_out, 0, static_cast<size_t>(M) * kH * sizeof(float), cl.streams[r]));

            WormholeEpilogueSink sh_sink{};
            sh_sink.wave_sync = cl.d_wave_sync[r];
            ds41::decode_fused::launch_shared_w2_p12(
                moe[r].d_sh_a_fp8, moe[r].d_sh_a_sc, moe[r].d_sh_w_fp8, moe[r].d_sh_w_sc,
                moe[r].d_sh_out, M, kH, kISh, 0, kISh, cl.aux_streams[r], -1, nullptr, nullptr, sh_sink);
            CHECK_CUDA(cudaEventRecord(ev_sh_done[r], cl.aux_streams[r]));

            launch_ring_wormhole_begin_op(
                cl.allocs[r].control_dev(), cl.allocs[r].dev_state(),
                op, M, kRingFlagDefault, cl.streams[r], /*use_pdl=*/false);
            reset_u32_kernel<<<1, 1, 0, cl.streams[r]>>>(moe[r].d_work_ctr);

            if (high_m) {
                launch_decode_w2_wormhole_p15o<WormholeTxLayout::WAVE_SUBQ_MAJOR>(
                    moe[r].d_moe_act_fp8, moe[r].d_moe_act_sc,
                    moe[r].d_expert_offs, moe[r].d_active_exp, moe[r].d_num_active,
                    moe[r].d_w2_ptrs, moe[r].d_s2_ptrs, moe[r].d_s2_offs_ptrs,
                    moe[r].d_expert_rows, moe[r].d_pair_slot, moe[r].d_sh_out,
                    moe[r].d_moe_scratch, moe[r].d_ticket, moe[r].d_work_ctr,
                    M, kI, kH, kSMs, cl.streams[r],
                    cl.allocs[r].control_dev(), cl.allocs[r].dev_state(),
                    cl.d_wave_sync[r], /*poll_shared_wave=*/true);
            } else {
                launch_decode_w2_wormhole_p15o<WormholeTxLayout::WAVE_MAJOR>(
                    moe[r].d_moe_act_fp8, moe[r].d_moe_act_sc,
                    moe[r].d_expert_offs, moe[r].d_active_exp, moe[r].d_num_active,
                    moe[r].d_w2_ptrs, moe[r].d_s2_ptrs, moe[r].d_s2_offs_ptrs,
                    moe[r].d_expert_rows, moe[r].d_pair_slot, moe[r].d_sh_out,
                    moe[r].d_moe_scratch, moe[r].d_ticket, moe[r].d_work_ctr,
                    M, kI, kH, kSMs, cl.streams[r],
                    cl.allocs[r].control_dev(), cl.allocs[r].dev_state(),
                    cl.d_wave_sync[r], /*poll_shared_wave=*/true);
            }
            CHECK_CUDA(cudaStreamWaitEvent(cl.streams[r], ev_sh_done[r], 0));
        }
        for (int r = 0; r < 4; ++r) {
            launch_ring_wormhole_wait_and_unpack(
                cl.allocs[r].control_dev(), cl.allocs[r].dev_state(),
                /*out_bf16=*/nullptr, moe[r].d_wh_out, M, cl.streams[r], 0ull,
                /*use_pdl=*/(M <= 16));
        }
        cl.sync_all_streams();
        cl.verify_healthy_and_drained("Test2");

        std::vector<float> h_got(static_cast<size_t>(M) * kH);
        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaMemcpy(h_got.data(), moe[r].d_wh_out,
                                  h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_got.size(); ++i) {
                const float ref_f32 = ref_sum4_f32(h_ref[0][i], h_ref[1][i], h_ref[2][i], h_ref[3][i]);
                if (!high_m) {
                    CHECK(f32_bits(h_got[i]) == f32_bits(ref_f32),
                          "MoE W2 Low-M bit diff rank=%d M=%d idx=%zu got=0x%08x ref=0x%08x",
                          r, M, i, f32_bits(h_got[i]), f32_bits(ref_f32));
                } else {
                    const uint16_t exp_bf16 = float_to_bf16_rn_host(ref_f32);
                    const uint32_t exp_f32_bits = static_cast<uint32_t>(exp_bf16) << 16;
                    CHECK(f32_bits(h_got[i]) == exp_f32_bits,
                          "MoE W2 High-M bit diff rank=%d M=%d idx=%zu got=0x%08x ref=0x%08x",
                          r, M, i, f32_bits(h_got[i]), exp_f32_bits);
                }
            }
        }
    }

    for (int r = 0; r < 4; ++r) cudaEventDestroy(ev_sh_done[r]);
    std::printf("[PASS] Test 2: Wave-Ordered shared_w2 (aux_stream) + launch_decode_w2_wormhole_p15o (M=1..192: 0 BIT DIFFS across all 4 ranks!)\n");
}

// ============================================================================
// Test 3: Pass 15C/15Q Fused PDL mHC Epilogue (M=1 1-CTA, M=6,8 Low-M, M=12,16 High-M)
// ============================================================================
void test_fused_mhc_epilogue_wormhole_exact(LiveRing4Cluster& cl) {
    constexpr int kMaxM = 16;
    std::array<uint8_t*, 4> d_mid_fp8{}, d_mid_sc{}, d_w_fp8{}, d_w_sc{};
    std::array<float*, 4>   d_ref_local{};

    // Shared mHC inputs (identical across ranks in TP4!)
    __nv_bfloat16* d_h4_in = nullptr;
    float* d_hc_post = nullptr;
    float* d_hc_comb = nullptr;
    float* d_pre_mix = nullptr;
    __nv_bfloat16* d_norm_w = nullptr;

    std::mt19937 rng(7777);
    auto rand_f = [&]() { return (static_cast<float>(rng() & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f; };
    std::vector<__nv_bfloat16> h_h4_in(static_cast<size_t>(kMaxM) * 4 * kH);
    std::vector<float> h_post(static_cast<size_t>(kMaxM) * 4);
    std::vector<float> h_comb(static_cast<size_t>(kMaxM) * 16);
    std::vector<float> h_pm(static_cast<size_t>(kMaxM) * 4);
    std::vector<__nv_bfloat16> h_nw(kH);
    for (auto& v : h_h4_in) v = __float2bfloat16(rand_f());
    for (auto& v : h_post) v = rand_f();
    for (auto& v : h_comb) v = rand_f();
    for (auto& v : h_pm) v = rand_f();
    for (auto& v : h_nw) v = __float2bfloat16(0.5f + std::fabs(rand_f()));

    CHECK_CUDA(cudaMalloc(&d_h4_in, h_h4_in.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_hc_post, h_post.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hc_comb, h_comb.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pre_mix, h_pm.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_norm_w, h_nw.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_h4_in, h_h4_in.data(), h_h4_in.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_hc_post, h_post.data(), h_post.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_hc_comb, h_comb.data(), h_comb.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pre_mix, h_pm.data(), h_pm.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_norm_w, h_nw.data(), h_nw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    struct MhcOutputs {
        __nv_bfloat16* h4_out = nullptr;
        float* rsqrt = nullptr;
        __nv_bfloat16* x_out = nullptr;
        uint8_t* fp8 = nullptr;
        uint8_t* sc = nullptr;
        ds41::pdl_epilogue::PdlEpilogueScratch* scratch = nullptr;
        void alloc() {
            CHECK_CUDA(cudaMalloc(&h4_out, static_cast<size_t>(kMaxM) * 4 * kH * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&rsqrt, static_cast<size_t>(kMaxM) * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&x_out, static_cast<size_t>(kMaxM) * kH * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&fp8, static_cast<size_t>(kMaxM) * kH));
            CHECK_CUDA(cudaMalloc(&sc, static_cast<size_t>(kMaxM) * (kH / 32)));
            CHECK_CUDA(cudaMalloc(&scratch, sizeof(ds41::pdl_epilogue::PdlEpilogueScratch)));
            CHECK_CUDA(cudaMemset(scratch, 0, sizeof(ds41::pdl_epilogue::PdlEpilogueScratch)));
        }
        void free_all() {
            cudaFree(h4_out); cudaFree(rsqrt); cudaFree(x_out);
            cudaFree(fp8); cudaFree(sc); cudaFree(scratch);
        }
    };
    std::array<MhcOutputs, 4> ref_out, wh_out;
    for (int r = 0; r < 4; ++r) {
        ref_out[r].alloc();
        wh_out[r].alloc();
        std::vector<uint8_t> h_a(static_cast<size_t>(kMaxM) * kWobK), h_as(static_cast<size_t>(kMaxM) * (kWobK / 32));
        std::vector<uint8_t> h_w(static_cast<size_t>(kH) * kWobK), h_ws(static_cast<size_t>(kH) * (kWobK / 32));
        fill_random_mxfp8(h_a, h_as, 8000u + static_cast<uint32_t>(r));
        fill_random_mxfp8(h_w, h_ws, 9000u + static_cast<uint32_t>(r));
        CHECK_CUDA(cudaMalloc(&d_mid_fp8[r], h_a.size()));
        CHECK_CUDA(cudaMalloc(&d_mid_sc[r], h_as.size()));
        CHECK_CUDA(cudaMalloc(&d_w_fp8[r], h_w.size()));
        CHECK_CUDA(cudaMalloc(&d_w_sc[r], h_ws.size()));
        CHECK_CUDA(cudaMalloc(&d_ref_local[r], static_cast<size_t>(kMaxM) * kH * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_mid_fp8[r], h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_mid_sc[r], h_as.data(), h_as.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_w_fp8[r], h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_w_sc[r], h_ws.data(), h_ws.size(), cudaMemcpyHostToDevice));
    }

    for (int M : {1, 6, 8, 12, 16}) {
        const bool high_m = (M > kRingWormholeLowMMaxM);
        const float eps = 1e-6f;

        // 1. Reference path: standard GpuDirectRing (ALLREDUCE_F32_1HOP or RS_F32_AG_BF16_2ROUND) + non-Wormhole fused mHC!
        for (int r = 0; r < 4; ++r) {
            ds41::decode_fused::launch_wo_b_p12(
                d_mid_fp8[r], d_mid_sc[r], d_w_fp8[r], d_w_sc[r],
                d_ref_local[r], M, kH, kWobK, 0, kWobK, cl.streams[r]);
            const GpuDirectRingOp ref_op = high_m
                ? GpuDirectRingOp::RS_F32_AG_BF16_2ROUND
                : GpuDirectRingOp::ALLREDUCE_F32_1HOP;
            ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, cl.streams[r]>>>(
                cl.allocs[r].control_dev(), cl.allocs[r].dev_state(), 40000000u);
            ds41_ring_stage_tx_f32_kernel<<<16, 256, 0, cl.streams[r]>>>(
                cl.allocs[r].control_dev(), d_ref_local[r],
                static_cast<uint64_t>(M) * kH, cl.allocs[r].dev_state());
            ds41_ring_signal_ready_kernel<<<1, 1, 0, cl.streams[r]>>>(
                cl.allocs[r].control_dev(), ref_op,
                static_cast<uint64_t>(M) * kH, static_cast<uint32_t>(sizeof(float)),
                kRingFlagDefault, cl.allocs[r].dev_state());
        }
        for (int r = 0; r < 4; ++r) {
            if (high_m) {
                ds41_ring_wait_bf16ag_1thread_kernel<<<1, 32, 0, cl.streams[r]>>>(
                    cl.allocs[r].control_dev(), static_cast<uint64_t>(M) * kH,
                    40000000u, 0ull, cl.allocs[r].dev_state());
                CHECK_CUDA(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                    /*allow_pdl=*/false, cl.allocs[r].control_dev(), cl.allocs[r].dev_state(), 0ull,
                    d_h4_in, d_hc_post, d_hc_comb, d_pre_mix, d_norm_w,
                    ref_out[r].h4_out, ref_out[r].rsqrt, ref_out[r].x_out, ref_out[r].fp8, ref_out[r].sc,
                    ref_out[r].scratch, M, kH, eps, cl.streams[r], /*wormhole_subq=*/false));
            } else {
                ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, cl.streams[r]>>>(
                    cl.allocs[r].control_dev(), static_cast<uint64_t>(M) * kH * sizeof(float),
                    40000000u, 0ull, cl.allocs[r].dev_state());
                CHECK_CUDA(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                    /*allow_pdl=*/false, cl.allocs[r].control_dev(), cl.allocs[r].dev_state(), 0ull,
                    /*self_f32=*/nullptr, d_h4_in, d_hc_post, d_hc_comb, d_pre_mix, d_norm_w,
                    ref_out[r].h4_out, ref_out[r].rsqrt, ref_out[r].x_out, ref_out[r].fp8, ref_out[r].sc,
                    ref_out[r].scratch, M, kH, eps, cl.streams[r], /*wormhole_wave_major=*/false));
            }
        }
        cl.sync_all_streams();
        cl.verify_healthy_and_drained("Test3-ref");

        // 2. Live Wormhole path (including 1-CTA fused wait+reduce4+mHC for M==1!)
        for (int r = 0; r < 4; ++r) {
            const GpuDirectRingOp wh_op = high_m
                ? GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16
                : GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR;
            launch_ring_wormhole_begin_op(
                cl.allocs[r].control_dev(), cl.allocs[r].dev_state(),
                wh_op, M, kRingFlagDefault, cl.streams[r], /*use_pdl=*/false);

            WormholeEpilogueSink sink{};
            sink.ring_ctrl = cl.allocs[r].control_dev();
            sink.ring_ds   = cl.allocs[r].dev_state();
            sink.wave_sync = cl.d_wave_sync[r];
            sink.tx_layout = high_m ? WormholeTxLayout::WAVE_SUBQ_MAJOR : WormholeTxLayout::WAVE_MAJOR;

            ds41::decode_fused::launch_wo_b_p12(
                d_mid_fp8[r], d_mid_sc[r], d_w_fp8[r], d_w_sc[r],
                d_ref_local[r], M, kH, kWobK, 0, kWobK, cl.streams[r], -1, sink);
        }
        for (int r = 0; r < 4; ++r) {
            if (M == 1) {
                ds41::pdl_epilogue::ds41_ring_wait_reduce4_f32_fused_mhc_1cta_kernel<false, true>
                    <<<1, 256, 0, cl.streams[r]>>>(
                        cl.allocs[r].control_dev(), cl.allocs[r].dev_state(), 0ull,
                        /*self_f32=*/nullptr, d_h4_in, d_hc_post, d_hc_comb, d_pre_mix, d_norm_w,
                        wh_out[r].h4_out, wh_out[r].rsqrt, wh_out[r].x_out, wh_out[r].fp8, wh_out[r].sc,
                        kH, eps, 40000000u);
            } else if (high_m) {
                ds41_ring_wormhole_wait_waves_1warp_kernel<false><<<1, 32, 0, cl.streams[r]>>>(
                    cl.allocs[r].control_dev(), cl.allocs[r].dev_state(), 0ull, 40000000u);
                CHECK_CUDA(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                    /*allow_pdl=*/false, cl.allocs[r].control_dev(), cl.allocs[r].dev_state(), 0ull,
                    d_h4_in, d_hc_post, d_hc_comb, d_pre_mix, d_norm_w,
                    wh_out[r].h4_out, wh_out[r].rsqrt, wh_out[r].x_out, wh_out[r].fp8, wh_out[r].sc,
                    wh_out[r].scratch, M, kH, eps, cl.streams[r], /*wormhole_subq=*/true));
            } else {
                ds41_ring_wormhole_wait_waves_1warp_kernel<false><<<1, 32, 0, cl.streams[r]>>>(
                    cl.allocs[r].control_dev(), cl.allocs[r].dev_state(), 0ull, 40000000u);
                CHECK_CUDA(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                    /*allow_pdl=*/false, cl.allocs[r].control_dev(), cl.allocs[r].dev_state(), 0ull,
                    /*self_f32=*/nullptr, d_h4_in, d_hc_post, d_hc_comb, d_pre_mix, d_norm_w,
                    wh_out[r].h4_out, wh_out[r].rsqrt, wh_out[r].x_out, wh_out[r].fp8, wh_out[r].sc,
                    wh_out[r].scratch, M, kH, eps, cl.streams[r], /*wormhole_wave_major=*/true));
            }
        }
        cl.sync_all_streams();
        cl.verify_healthy_and_drained("Test3-wh");

        // 3. Bit-exact comparison on ALL 5 mHC output tensors across all 4 ranks!
        auto cmp_bytes = [&](const void* a, const void* b, size_t nbytes, const char* tag, int r) {
            std::vector<uint8_t> ha(nbytes), hb(nbytes);
            CHECK_CUDA(cudaMemcpy(ha.data(), a, nbytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hb.data(), b, nbytes, cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(ha.data(), hb.data(), nbytes) == 0,
                  "Fused mHC diff tag=%s rank=%d M=%d", tag, r, M);
        };
        for (int r = 0; r < 4; ++r) {
            cmp_bytes(ref_out[r].h4_out, wh_out[r].h4_out, static_cast<size_t>(M) * 4 * kH * 2, "h4_out", r);
            cmp_bytes(ref_out[r].rsqrt,  wh_out[r].rsqrt,  static_cast<size_t>(M) * 4, "rsqrt", r);
            cmp_bytes(ref_out[r].x_out,  wh_out[r].x_out,  static_cast<size_t>(M) * kH * 2, "x_out", r);
            cmp_bytes(ref_out[r].fp8,    wh_out[r].fp8,    static_cast<size_t>(M) * kH, "fp8", r);
            cmp_bytes(ref_out[r].sc,     wh_out[r].sc,     static_cast<size_t>(M) * (kH / 32), "sc", r);
        }
    }

    for (int r = 0; r < 4; ++r) {
        ref_out[r].free_all(); wh_out[r].free_all();
        cudaFree(d_mid_fp8[r]); cudaFree(d_mid_sc[r]);
        cudaFree(d_w_fp8[r]); cudaFree(d_w_sc[r]); cudaFree(d_ref_local[r]);
    }
    cudaFree(d_h4_in); cudaFree(d_hc_post); cudaFree(d_hc_comb); cudaFree(d_pre_mix); cudaFree(d_norm_w);
    std::printf("[PASS] Test 3: Pass 15C/15Q Fused PDL mHC Epilogue (M=1 1-CTA + M=6,8 Low-M + M=12,16 High-M: 0 BIT DIFFS across all 5 outputs x 4 ranks!)\n");
}

// ============================================================================
// Test 4: Real Full-Pipeline CUDA Graph Capture + 220 Back-to-Back Replays!
//   Rank 0 captures ONE complete CUDA Graph on GB10 containing:
//     Op A: Wormhole Low-M M=6 wo_b_p12 (PDL=ON) -> wait & unpack (PDL=ON)
//     Op B: Interleaved normal ALLGATHER_BYTES_1HOP (4 KiB/rank)
//     Op C: Multi-stream fork (aux_stream wave-ordered shared_w2_p12) +
//           Wormhole High-M M=24 W2 -> join -> wait & unpack
//   Ranks 1..3 run on 3 live Grace CPU peer threads driving their own real
//   GpuDirectRingProxy threads over CU_MEM_HOST_NUMA Direct-MR loopback!
//   Replays 220 times back-to-back = 660 live GPU-graph collectives!
// ============================================================================
void test_cuda_graph_220_replays(LiveRing4Cluster& cl, std::array<SyntheticMoeW2Fixture, 4>& moe) {
    constexpr int kM_low  = 6;
    constexpr int kM_high = 24;
    constexpr size_t kAgChunkB = 4096u;
    constexpr int kReplays = 220;

    std::array<uint8_t*, 4> d_ag_tx{}, d_ag_rx{};
    std::array<std::vector<uint8_t>, 4> h_ag_in;
    cudaEvent_t ev_moe_in = nullptr, ev_sh_done = nullptr;
    cudaGraph_t graph0 = nullptr;
    cudaGraphExec_t exec0 = nullptr;

    std::array<uint8_t*, 4> d_wob_a{}, d_wob_as{}, d_wob_w{}, d_wob_ws{};
    std::array<float*, 4>   d_wob_ref{}, d_wob_out{};

    for (int r = 0; r < 4; ++r) {
        moe[r].prepare_routing(kM_high, 12000u + static_cast<uint32_t>(r));

        std::vector<uint8_t> h_a(static_cast<size_t>(kM_low) * kWobK);
        std::vector<uint8_t> h_as(static_cast<size_t>(kM_low) * (kWobK / 32));
        std::vector<uint8_t> h_w(static_cast<size_t>(kH) * kWobK);
        std::vector<uint8_t> h_ws(static_cast<size_t>(kH) * (kWobK / 32));
        fill_random_mxfp8(h_a, h_as, 13000u + static_cast<uint32_t>(r));
        fill_random_mxfp8(h_w, h_ws, 14000u + static_cast<uint32_t>(r));
        CHECK_CUDA(cudaMalloc(&d_wob_a[r], h_a.size()));
        CHECK_CUDA(cudaMalloc(&d_wob_as[r], h_as.size()));
        CHECK_CUDA(cudaMalloc(&d_wob_w[r], h_w.size()));
        CHECK_CUDA(cudaMalloc(&d_wob_ws[r], h_ws.size()));
        CHECK_CUDA(cudaMalloc(&d_wob_ref[r], static_cast<size_t>(kM_low) * kH * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_wob_out[r], static_cast<size_t>(kM_low) * kH * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_wob_a[r], h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wob_as[r], h_as.data(), h_as.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wob_w[r], h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wob_ws[r], h_ws.data(), h_ws.size(), cudaMemcpyHostToDevice));

        h_ag_in[r].resize(kAgChunkB);
        for (size_t i = 0; i < kAgChunkB; ++i) h_ag_in[r][i] = static_cast<uint8_t>((r * 53u + i * 7u) & 0xFFu);
        CHECK_CUDA(cudaMalloc(&d_ag_tx[r], kAgChunkB));
        CHECK_CUDA(cudaMalloc(&d_ag_rx[r], 4u * kAgChunkB));
        CHECK_CUDA(cudaMemcpy(d_ag_tx[r], h_ag_in[r].data(), kAgChunkB, cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_moe_in, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_sh_done, cudaEventDisableTiming));

    // Compute exact golden local contributions BEFORE graph capture
    for (int r = 0; r < 4; ++r) {
        ds41::decode_fused::launch_wo_b_p12(
            d_wob_a[r], d_wob_as[r], d_wob_w[r], d_wob_ws[r],
            d_wob_ref[r], kM_low, kH, kWobK, 0, kWobK, cl.streams[r]);
        ds41::decode_fused::launch_shared_w2_p12(
            moe[r].d_sh_a_fp8, moe[r].d_sh_a_sc, moe[r].d_sh_w_fp8, moe[r].d_sh_w_sc,
            moe[r].d_sh_out, kM_high, kH, kISh, 0, kISh, cl.streams[r]);
        reset_u32_kernel<<<1, 1, 0, cl.streams[r]>>>(moe[r].d_work_ctr);
        ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
            moe[r].d_moe_act_fp8, moe[r].d_moe_act_sc,
            moe[r].d_expert_offs, moe[r].d_active_exp, moe[r].d_num_active,
            moe[r].d_w2_ptrs, moe[r].d_s2_ptrs, moe[r].d_s2_offs_ptrs,
            moe[r].d_expert_rows, moe[r].d_pair_slot, moe[r].d_sh_out,
            moe[r].d_ref_out, moe[r].d_ticket, moe[r].d_work_ctr,
            kM_high, kI, kH, kSMs, cl.streams[r]);
    }
    cl.sync_all_streams();
    std::array<std::vector<float>, 4> h_wob_ref, h_moe_ref;
    std::array<std::vector<float>, 4> h_wob_wm, h_moe_subq;
    for (int r = 0; r < 4; ++r) {
        h_wob_ref[r].resize(static_cast<size_t>(kM_low) * kH);
        h_moe_ref[r].resize(static_cast<size_t>(kM_high) * kH);
        CHECK_CUDA(cudaMemcpy(h_wob_ref[r].data(), d_wob_ref[r], h_wob_ref[r].size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_moe_ref[r].data(), moe[r].d_ref_out, h_moe_ref[r].size() * sizeof(float), cudaMemcpyDeviceToHost));
        // Pre-pack peer host buffers in WAVE_MAJOR (for M=6 wo_b) and WAVE_SUBQ_MAJOR (for M=24 W2)
        h_wob_wm[r].resize(static_cast<size_t>(kM_low) * kH);
        for (int m = 0; m < kM_low; ++m) {
            for (int c = 0; c < kH; ++c) {
                h_wob_wm[r][wormhole_tx_index_low_m(kM_low, m, c)] = h_wob_ref[r][static_cast<size_t>(m) * kH + c];
            }
        }
        h_moe_subq[r].resize(static_cast<size_t>(kM_high) * kH);
        for (int m = 0; m < kM_high; ++m) {
            for (int c = 0; c < kH; ++c) {
                h_moe_subq[r][wormhole_tx_index_high_m(kM_high, m, c)] = h_moe_ref[r][static_cast<size_t>(m) * kH + c];
            }
        }
    }

    // Capture ONE complete CUDA Graph on Rank 0 (GB10 GPU)!
    {
        constexpr int r = 0;
        CHECK_CUDA(cudaStreamBeginCapture(cl.streams[r], cudaStreamCaptureModeRelaxed));

        // Op A: Low-M M=6 wo_b Wormhole (PDL ON!)
        launch_ring_wormhole_begin_op(
            cl.allocs[r].control_dev(), cl.allocs[r].dev_state(),
            GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR, kM_low, kRingFlagDefault, cl.streams[r], false);
        WormholeEpilogueSink wob_sink{};
        wob_sink.ring_ctrl = cl.allocs[r].control_dev();
        wob_sink.ring_ds   = cl.allocs[r].dev_state();
        wob_sink.wave_sync = cl.d_wave_sync[r];
        wob_sink.tx_layout = WormholeTxLayout::WAVE_MAJOR;
        ds41::decode_fused::launch_wo_b_p12(
            d_wob_a[r], d_wob_as[r], d_wob_w[r], d_wob_ws[r],
            d_wob_out[r], kM_low, kH, kWobK, 0, kWobK, cl.streams[r], -1, wob_sink);
        launch_ring_wormhole_wait_and_unpack(
            cl.allocs[r].control_dev(), cl.allocs[r].dev_state(),
            nullptr, d_wob_out[r], kM_low, cl.streams[r], 0ull, true);

        // Op B: Interleaved normal ALLGATHER_BYTES_1HOP (1-CTA stage+signal -> 1-CTA wait+unpack!)
        ds41_ring_stage_and_signal_bytes_1cta_kernel<<<1, 256, 0, cl.streams[r]>>>(
            cl.allocs[r].control_dev(), d_ag_tx[r], kAgChunkB, kRingFlagDefault, cl.allocs[r].dev_state());
        ds41_ring_wait_and_unpack_allgather_bytes_1cta_kernel<<<1, 256, 0, cl.streams[r]>>>(
            cl.allocs[r].control_dev(), d_ag_rx[r], kAgChunkB, kAgChunkB, 0ull, 0u, 40000000u, 0ull, cl.allocs[r].dev_state());

        // Op C: Multi-stream fork (aux_stream shared_w2 wave-sync) + High-M M=24 W2 Wormhole
        CHECK_CUDA(cudaEventRecord(ev_moe_in, cl.streams[r]));
        CHECK_CUDA(cudaStreamWaitEvent(cl.aux_streams[r], ev_moe_in, 0));
        WormholeEpilogueSink sh_sink{};
        sh_sink.wave_sync = cl.d_wave_sync[r];
        ds41::decode_fused::launch_shared_w2_p12(
            moe[r].d_sh_a_fp8, moe[r].d_sh_a_sc, moe[r].d_sh_w_fp8, moe[r].d_sh_w_sc,
            moe[r].d_sh_out, kM_high, kH, kISh, 0, kISh, cl.aux_streams[r], -1, nullptr, nullptr, sh_sink);
        CHECK_CUDA(cudaEventRecord(ev_sh_done, cl.aux_streams[r]));

        launch_ring_wormhole_begin_op(
            cl.allocs[r].control_dev(), cl.allocs[r].dev_state(),
            GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16, kM_high, kRingFlagDefault, cl.streams[r], false);
        reset_u32_kernel<<<1, 1, 0, cl.streams[r]>>>(moe[r].d_work_ctr);
        launch_decode_w2_wormhole_p15o<WormholeTxLayout::WAVE_SUBQ_MAJOR>(
            moe[r].d_moe_act_fp8, moe[r].d_moe_act_sc,
            moe[r].d_expert_offs, moe[r].d_active_exp, moe[r].d_num_active,
            moe[r].d_w2_ptrs, moe[r].d_s2_ptrs, moe[r].d_s2_offs_ptrs,
            moe[r].d_expert_rows, moe[r].d_pair_slot, moe[r].d_sh_out,
            moe[r].d_moe_scratch, moe[r].d_ticket, moe[r].d_work_ctr,
            kM_high, kI, kH, kSMs, cl.streams[r],
            cl.allocs[r].control_dev(), cl.allocs[r].dev_state(),
            cl.d_wave_sync[r], /*poll_shared_wave=*/true);
        CHECK_CUDA(cudaStreamWaitEvent(cl.streams[r], ev_sh_done, 0));
        launch_ring_wormhole_wait_and_unpack(
            cl.allocs[r].control_dev(), cl.allocs[r].dev_state(),
            nullptr, moe[r].d_wh_out, kM_high, cl.streams[r], 0ull, false);

        CHECK_CUDA(cudaStreamEndCapture(cl.streams[r], &graph0));
        CHECK_CUDA(cudaGraphInstantiate(&exec0, graph0, nullptr, nullptr, 0));
    }

    // Launch 3 live peer threads for Ranks 1..3 matching Rank 0's exact 3 ops x 220 replays!
    std::array<std::thread, 3> peer_threads;
    for (int r = 1; r < 4; ++r) {
        peer_threads[r - 1] = std::thread([&, r]() {
            auto* ctrl = cl.allocs[r].control_host();
            const size_t wob_wb  = wormhole_wave_bytes_low_m(kM_low);
            const size_t moe_wb  = 4u * wormhole_subq_f32_bytes(kM_high);
            for (int rep = 0; rep < kReplays; ++rep) {
                // Op A: Wormhole Low-M M=6
                uint64_t seq_a = 0ull;
                CHECK(ring_host_wormhole_begin_op(
                          ctrl, GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR, kM_low, kRingFlagDefault, &seq_a),
                      "peer r=%d rep=%d OpA begin failed", r, rep);
                auto& sa = ctrl->slots[ring_slot_index(seq_a, ctrl->initial_seq)];
                for (int w = 0; w < 4; ++w) {
                    std::memcpy(sa.tx_buf + static_cast<size_t>(w) * wob_wb,
                                reinterpret_cast<const uint8_t*>(h_wob_wm[r].data()) + static_cast<size_t>(w) * wob_wb,
                                wob_wb);
                    ring_host_wormhole_signal_wave(ctrl, seq_a, w);
                }
                CHECK(ring_host_wormhole_wait_waves(ctrl, seq_a), "peer r=%d rep=%d OpA wait failed", r, rep);

                // Op B: ALLGATHER_BYTES_1HOP
                uint64_t seq_b = 0ull;
                CHECK(ring_host_try_stage_and_submit_bytes(
                          ctrl, h_ag_in[r].data(), GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                          kAgChunkB, kRingFlagDefault, &seq_b),
                      "peer r=%d rep=%d OpB submit failed", r, rep);
                CHECK(ring_host_wait_slot(ctrl, seq_b), "peer r=%d rep=%d OpB wait failed", r, rep);

                // Op C: Wormhole High-M M=24
                uint64_t seq_c = 0ull;
                CHECK(ring_host_wormhole_begin_op(
                          ctrl, GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16, kM_high, kRingFlagDefault, &seq_c),
                      "peer r=%d rep=%d OpC begin failed", r, rep);
                auto& sc = ctrl->slots[ring_slot_index(seq_c, ctrl->initial_seq)];
                for (int w = 0; w < 4; ++w) {
                    std::memcpy(sc.tx_buf + static_cast<size_t>(w) * moe_wb,
                                reinterpret_cast<const uint8_t*>(h_moe_subq[r].data()) + static_cast<size_t>(w) * moe_wb,
                                moe_wb);
                    ring_host_wormhole_signal_wave(ctrl, seq_c, w);
                }
                CHECK(ring_host_wormhole_wait_waves(ctrl, seq_c), "peer r=%d rep=%d OpC wait failed", r, rep);
            }
        });
    }

    // Replay Rank 0's captured CUDA Graph 220 times back-to-back on GB10!
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < kReplays; ++rep) {
        CHECK_CUDA(cudaGraphLaunch(exec0, cl.streams[0]));
        if ((rep % 10) == 9 || rep == kReplays - 1) {
            CHECK_CUDA(cudaStreamSynchronize(cl.streams[0]));
        }
    }
    for (auto& th : peer_threads) th.join();
    const double total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    // Re-sync dev_state for ranks 1..3 so subsequent GPU tests see updated gpu_seq_counter!
    for (int r = 1; r < 4; ++r) CHECK(cl.allocs[r].sync_dev_state(), "post-graph sync_dev_state failed r=%d", r);
    cl.verify_healthy_and_drained("Test4");

    // Verify 0-ULP bit-exact outputs on Rank 0 after 220 captured CUDA Graph replays!
    std::vector<float> h_wob_got(static_cast<size_t>(kM_low) * kH);
    std::vector<float> h_moe_got(static_cast<size_t>(kM_high) * kH);
    std::vector<uint8_t> h_ag_got(4u * kAgChunkB);
    CHECK_CUDA(cudaMemcpy(h_wob_got.data(), d_wob_out[0], h_wob_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_moe_got.data(), moe[0].d_wh_out, h_moe_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ag_got.data(), d_ag_rx[0], h_ag_got.size(), cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < h_wob_got.size(); ++i) {
        const float ref = ref_sum4_f32(h_wob_ref[0][i], h_wob_ref[1][i], h_wob_ref[2][i], h_wob_ref[3][i]);
        CHECK(f32_bits(h_wob_got[i]) == f32_bits(ref), "Graph wo_b diff idx=%zu", i);
    }
    for (size_t i = 0; i < h_moe_got.size(); ++i) {
        const float ref = ref_sum4_f32(h_moe_ref[0][i], h_moe_ref[1][i], h_moe_ref[2][i], h_moe_ref[3][i]);
        const uint32_t exp_bits = static_cast<uint32_t>(float_to_bf16_rn_host(ref)) << 16;
        CHECK(f32_bits(h_moe_got[i]) == exp_bits, "Graph MoE W2 diff idx=%zu", i);
    }
    for (int src = 0; src < 4; ++src) {
        for (size_t i = 0; i < kAgChunkB; ++i) {
            CHECK(h_ag_got[static_cast<size_t>(src) * kAgChunkB + i] == h_ag_in[src][i],
                  "Graph AG diff src=%d idx=%zu", src, i);
        }
    }

    cudaGraphExecDestroy(exec0); cudaGraphDestroy(graph0);
    cudaEventDestroy(ev_moe_in); cudaEventDestroy(ev_sh_done);
    for (int r = 0; r < 4; ++r) {
        cudaFree(d_wob_a[r]); cudaFree(d_wob_as[r]); cudaFree(d_wob_w[r]); cudaFree(d_wob_ws[r]);
        cudaFree(d_wob_ref[r]); cudaFree(d_wob_out[r]);
        cudaFree(d_ag_tx[r]); cudaFree(d_ag_rx[r]);
    }
    std::printf("[PASS] Test 4: CUDA Graph Capture + %d Replays (Rank 0 GB10 Graph w/ PDL + aux_stream + 3 live peer ranks = %d Wormhole + %d AG = %d ops, %.1f ms total, %.1f us/replay: 0 BIT DIFFS, 0 DEADLOCKS, 0 FAULTS!)\n",
                kReplays, kReplays * 2, kReplays, kReplays * 3, total_ms, (total_ms * 1000.0) / kReplays);
}

// ============================================================================
// Test 5: Real Uncontended Grace-C2C + GB10 Wave-Overlap Latency Measurement
//   Rank 0 runs on ALL 48 SMs of GB10; Ranks 1..3 run on 3 live Grace peer
//   threads over CU_MEM_HOST_NUMA Direct-MR with realistic per-wave wire delay!
// ============================================================================
void test_wave_overlap_latency_measurement(LiveRing4Cluster& cl, std::array<SyntheticMoeW2Fixture, 4>& moe) {
    int64_t* d_t0 = nullptr;
    int64_t* d_t_end = nullptr;
    int64_t* d_wave_clk = nullptr;
    CHECK_CUDA(cudaMalloc(&d_t0, sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&d_t_end, sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&d_wave_clk, 4 * sizeof(int64_t)));

    // Realistic per-peer ConnectX-7 wire delay per wave:
    //   C1 (M=6, 30 KiB/wave): ~12 us/peer -> ~36 us/wave (144 us serialized)
    //   C16 (M=64, 80 KiB/subq): ~25 us/peer -> RS+AG per wave (~600 us serialized)
    struct Case { int M; uint32_t sim_wire_us; const char* label; };
    const Case cases[2] = {
        {6,  12u, "C1 (M=6, Low-M 1-hop)"},
        {64, 25u, "C16 (M=64, High-M RS+AG)"},
    };

    for (const auto& c : cases) {
        const bool high_m = (c.M > kRingWormholeLowMMaxM);
        const GpuDirectRingOp wh_op = high_m
            ? GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16
            : GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR;
        const GpuDirectRingOp base_op = high_m
            ? GpuDirectRingOp::RS_F32_AG_BF16_2ROUND
            : GpuDirectRingOp::ALLREDUCE_F32_1HOP;

        moe[0].prepare_routing(c.M, 20000u + static_cast<uint32_t>(c.M * 13));
        ds41::decode_fused::launch_shared_w2_p12(
            moe[0].d_sh_a_fp8, moe[0].d_sh_a_sc, moe[0].d_sh_w_fp8, moe[0].d_sh_w_sc,
            moe[0].d_sh_out, c.M, kH, kISh, 0, kISh, cl.streams[0]);
        CHECK_CUDA(cudaStreamSynchronize(cl.streams[0]));

        cl.fabric.set_simulated_wire_delay_us(c.sim_wire_us);
        constexpr int kIters = 10;
        std::vector<double> wh_e2e_us, base_e2e_us;
        double w_rel_avg[4]{0, 0, 0, 0};

        // Synchronize Ranks 1..3 peer threads cleanly with Rank 0 across Wormhole + Baseline iterations
        for (int it = -2; it < kIters; ++it) {
            // A. Wormhole 4-wave cut-through: peers release wave w as soon as Rank 0's GPU releases wave w!
            auto* ctrl0 = cl.allocs[0].control_host();
            const uint64_t expected_wh_seq = ctrl0->gpu_seq_counter + 1ull;
            const uint32_t expected_wh_sidx = ring_slot_index(expected_wh_seq, ctrl0->initial_seq);

            std::array<std::thread, 3> pth_wh;
            for (int r = 1; r < 4; ++r) {
                pth_wh[r - 1] = std::thread([&, r]() {
                    auto* ctrl = cl.allocs[r].control_host();
                    uint64_t seq = 0ull;
                    CHECK(ring_host_wormhole_begin_op(ctrl, wh_op, static_cast<uint32_t>(c.M), kRingFlagDefault, &seq),
                          "bench wh begin failed");
                    // Mirror Rank 0's real GB10 wave-0..3 cadence so peer waves hit the wire in lockstep!
                    for (int w = 0; w < 4; ++w) {
                        while (!ring_seq_reached(
                                   ring_host_load_acquire(&ctrl0->slots[expected_wh_sidx].gpu_wave_ready_seq[w].seq),
                                   expected_wh_seq)) {
                            ring_cpu_pause();
                        }
                        ring_host_wormhole_signal_wave(ctrl, seq, w);
                    }
                    CHECK(ring_host_wormhole_wait_waves(ctrl, seq), "bench wh wait failed");
                });
            }

            record_globaltimer_kernel<<<1, 1, 0, cl.streams[0]>>>(d_t0);
            launch_ring_wormhole_begin_op(
                cl.allocs[0].control_dev(), cl.allocs[0].dev_state(),
                wh_op, c.M, kRingFlagDefault, cl.streams[0], false);
            reset_u32_kernel<<<1, 1, 0, cl.streams[0]>>>(moe[0].d_work_ctr);
            if (high_m) {
                launch_decode_w2_wormhole_p15o<WormholeTxLayout::WAVE_SUBQ_MAJOR>(
                    moe[0].d_moe_act_fp8, moe[0].d_moe_act_sc,
                    moe[0].d_expert_offs, moe[0].d_active_exp, moe[0].d_num_active,
                    moe[0].d_w2_ptrs, moe[0].d_s2_ptrs, moe[0].d_s2_offs_ptrs,
                    moe[0].d_expert_rows, moe[0].d_pair_slot, moe[0].d_sh_out,
                    moe[0].d_moe_scratch, moe[0].d_ticket, moe[0].d_work_ctr,
                    c.M, kI, kH, kSMs, cl.streams[0],
                    cl.allocs[0].control_dev(), cl.allocs[0].dev_state(),
                    cl.d_wave_sync[0], /*poll_shared_wave=*/false, d_wave_clk);
            } else {
                launch_decode_w2_wormhole_p15o<WormholeTxLayout::WAVE_MAJOR>(
                    moe[0].d_moe_act_fp8, moe[0].d_moe_act_sc,
                    moe[0].d_expert_offs, moe[0].d_active_exp, moe[0].d_num_active,
                    moe[0].d_w2_ptrs, moe[0].d_s2_ptrs, moe[0].d_s2_offs_ptrs,
                    moe[0].d_expert_rows, moe[0].d_pair_slot, moe[0].d_sh_out,
                    moe[0].d_moe_scratch, moe[0].d_ticket, moe[0].d_work_ctr,
                    c.M, kI, kH, kSMs, cl.streams[0],
                    cl.allocs[0].control_dev(), cl.allocs[0].dev_state(),
                    cl.d_wave_sync[0], /*poll_shared_wave=*/false, d_wave_clk);
            }
            launch_ring_wormhole_wait_and_unpack(
                cl.allocs[0].control_dev(), cl.allocs[0].dev_state(),
                nullptr, moe[0].d_wh_out, c.M, cl.streams[0], 0ull, false);
            record_globaltimer_kernel<<<1, 1, 0, cl.streams[0]>>>(d_t_end);

            CHECK_CUDA(cudaStreamSynchronize(cl.streams[0]));
            for (auto& th : pth_wh) th.join();
            if (it >= 0) {
                int64_t h_t0 = 0, h_te = 0, h_wc[4]{};
                CHECK_CUDA(cudaMemcpy(&h_t0, d_t0, sizeof(int64_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(&h_te, d_t_end, sizeof(int64_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_wc, d_wave_clk, 4 * sizeof(int64_t), cudaMemcpyDeviceToHost));
                wh_e2e_us.push_back(static_cast<double>(h_te - h_t0) / 1000.0);
                for (int w = 0; w < 4; ++w) w_rel_avg[w] += static_cast<double>(h_wc[w] - h_t0) / 1000.0;
            }

            // B. Baseline non-overlapped W2 -> stage_and_submit -> wait -> unpack/reduce
            //    (Scale simulated delay by 4x for whole-tensor vs 1/4-wave packet!)
            cl.fabric.set_simulated_wire_delay_us(c.sim_wire_us * 4u);
            const uint64_t expected_base_seq = ctrl0->gpu_seq_counter + 1ull;
            const uint32_t expected_base_sidx = ring_slot_index(expected_base_seq, ctrl0->initial_seq);
            std::array<std::thread, 3> pth_base;
            for (int r = 1; r < 4; ++r) {
                pth_base[r - 1] = std::thread([&, r]() {
                    auto* ctrl = cl.allocs[r].control_host();
                    // Wait until Rank 0's GPU finishes W2 + staging and rings gpu_ready_seq!
                    while (!ring_seq_reached(
                               ring_host_load_acquire(&ctrl0->slots[expected_base_sidx].gpu_ready_seq),
                               expected_base_seq)) {
                        ring_cpu_pause();
                    }
                    const uint64_t seq = ring_host_submit_slot(
                        ctrl, base_op, static_cast<size_t>(c.M) * kH, sizeof(float), kRingFlagDefault);
                    CHECK(ring_host_wait_slot(ctrl, seq), "bench base wait failed");
                });
            }

            record_globaltimer_kernel<<<1, 1, 0, cl.streams[0]>>>(d_t0);
            reset_u32_kernel<<<1, 1, 0, cl.streams[0]>>>(moe[0].d_work_ctr);
            ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                moe[0].d_moe_act_fp8, moe[0].d_moe_act_sc,
                moe[0].d_expert_offs, moe[0].d_active_exp, moe[0].d_num_active,
                moe[0].d_w2_ptrs, moe[0].d_s2_ptrs, moe[0].d_s2_offs_ptrs,
                moe[0].d_expert_rows, moe[0].d_pair_slot, moe[0].d_sh_out,
                moe[0].d_ref_out, moe[0].d_ticket, moe[0].d_work_ctr,
                c.M, kI, kH, kSMs, cl.streams[0]);
            ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, cl.streams[0]>>>(
                cl.allocs[0].control_dev(), cl.allocs[0].dev_state(), 40000000u);
            ds41_ring_stage_tx_f32_kernel<<<16, 256, 0, cl.streams[0]>>>(
                cl.allocs[0].control_dev(), moe[0].d_ref_out,
                static_cast<uint64_t>(c.M) * kH, cl.allocs[0].dev_state());
            ds41_ring_signal_ready_kernel<<<1, 1, 0, cl.streams[0]>>>(
                cl.allocs[0].control_dev(), base_op,
                static_cast<uint64_t>(c.M) * kH, static_cast<uint32_t>(sizeof(float)),
                kRingFlagDefault, cl.allocs[0].dev_state());
            if (high_m) {
                ds41_ring_wait_bf16ag_1thread_kernel<<<1, 32, 0, cl.streams[0]>>>(
                    cl.allocs[0].control_dev(), static_cast<uint64_t>(c.M) * kH,
                    40000000u, 0ull, cl.allocs[0].dev_state());
                ds41_ring_unpack_bf16ag_vec_kernel<<<32, 256, 0, cl.streams[0]>>>(
                    cl.allocs[0].control_dev(), moe[0].d_ref_out, nullptr,
                    static_cast<uint64_t>(c.M) * kH, 0ull, cl.allocs[0].dev_state());
            } else {
                ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, cl.streams[0]>>>(
                    cl.allocs[0].control_dev(), static_cast<uint64_t>(c.M) * kH * sizeof(float),
                    40000000u, 0ull, cl.allocs[0].dev_state());
                ds41_ring_reduce4_f32_vec_kernel<<<32, 256, 0, cl.streams[0]>>>(
                    cl.allocs[0].control_dev(), moe[0].d_ref_out, nullptr,
                    static_cast<uint64_t>(c.M) * kH, 0ull, cl.allocs[0].dev_state());
            }
            record_globaltimer_kernel<<<1, 1, 0, cl.streams[0]>>>(d_t_end);

            CHECK_CUDA(cudaStreamSynchronize(cl.streams[0]));
            for (auto& th : pth_base) th.join();
            cl.fabric.set_simulated_wire_delay_us(c.sim_wire_us);
            if (it >= 0) {
                int64_t h_t0 = 0, h_te = 0;
                CHECK_CUDA(cudaMemcpy(&h_t0, d_t0, sizeof(int64_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(&h_te, d_t_end, sizeof(int64_t), cudaMemcpyDeviceToHost));
                base_e2e_us.push_back(static_cast<double>(h_te - h_t0) / 1000.0);
            }
        }
        cl.fabric.set_simulated_wire_delay_us(0u);
        for (int r = 1; r < 4; ++r) CHECK(cl.allocs[r].sync_dev_state(), "post-bench sync_dev_state failed r=%d", r);
        cl.verify_healthy_and_drained("Test5");

        std::sort(wh_e2e_us.begin(), wh_e2e_us.end());
        std::sort(base_e2e_us.begin(), base_e2e_us.end());
        const double wh_med   = wh_e2e_us[wh_e2e_us.size() / 2];
        const double base_med = base_e2e_us[base_e2e_us.size() / 2];
        for (int w = 0; w < 4; ++w) w_rel_avg[w] /= static_cast<double>(kIters);
        const double w0_frac = (w_rel_avg[3] > 0.0) ? (100.0 * w_rel_avg[0] / w_rel_avg[3]) : 0.0;
        const double exposed_tail_us = wh_med - w_rel_avg[3];
        std::printf("[BENCH] %s | waves_rel=[%.1f, %.1f, %.1f, %.1f] us (w0=%.1f%% of W2) | exposed_tail=%.1f us | WH_e2e=%.1f us vs Base_e2e=%.1f us (delta=%+.1f us)\n",
                    c.label, w_rel_avg[0], w_rel_avg[1], w_rel_avg[2], w_rel_avg[3],
                    w0_frac, exposed_tail_us, wh_med, base_med, wh_med - base_med);
    }

    cudaFree(d_t0); cudaFree(d_t_end); cudaFree(d_wave_clk);
}

// ============================================================================
// Test 6: Z2B-MXFP8 `try_launch_wo_b` (seq16 + wide_allwarp) + Unified Wormhole
//         across M = 1, 6, 8 (Low-M) and M = 12, 24, 48 (High-M) -> 0 BIT DIFFS!
// ============================================================================
void test_z2b_wob_wormhole_exact(LiveRing4Cluster& cl) {
    constexpr int kMaxM = 48;
    std::array<uint8_t*, 4> d_mid_fp8{}, d_mid_sc{}, d_w_fp8{}, d_w_sc{};
    std::array<float*, 4>   d_ref_local{}, d_wh_out{};
    std::array<ds41::z2b::RuntimeBridge, 4> bridges;

    for (int r = 0; r < 4; ++r) {
        std::vector<uint8_t> h_a(static_cast<size_t>(kMaxM) * kWobK);
        std::vector<uint8_t> h_as(static_cast<size_t>(kMaxM) * (kWobK / 32));
        std::vector<uint8_t> h_w(static_cast<size_t>(kH) * kWobK);
        std::vector<uint8_t> h_ws(static_cast<size_t>(kH / 32) * (kWobK / 32));
        fill_random_mxfp8(h_a, h_as, 31000u + static_cast<uint32_t>(r));
        fill_random_mxfp8(h_w, h_ws, 32000u + static_cast<uint32_t>(r));
        // Realistic Gaussian-like FP8 weight exponent distribution so Z2B compresses to <0.85x!
        {
            std::mt19937 wrng(32000u + static_cast<uint32_t>(r));
            for (size_t i = 0; i < h_w.size(); ++i) {
                const uint32_t u = wrng();
                const uint8_t sgn = static_cast<uint8_t>((u & 1u) << 7);
                const uint8_t mag = ((u % 10u) < 8u) ? static_cast<uint8_t>((u >> 1) & 0x37u)
                                                     : static_cast<uint8_t>((u >> 1) % 0x7Eu);
                h_w[i] = static_cast<uint8_t>(sgn | mag);
            }
        }

        CHECK_CUDA(cudaMalloc(&d_mid_fp8[r], h_a.size()));
        CHECK_CUDA(cudaMalloc(&d_mid_sc[r], h_as.size()));
        CHECK_CUDA(cudaMalloc(&d_w_fp8[r], h_w.size()));
        CHECK_CUDA(cudaMalloc(&d_w_sc[r], h_ws.size()));
        CHECK_CUDA(cudaMalloc(&d_ref_local[r], static_cast<size_t>(kMaxM) * kH * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_wh_out[r], static_cast<size_t>(kMaxM) * kH * sizeof(float)));

        CHECK_CUDA(cudaMemcpy(d_mid_fp8[r], h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_mid_sc[r], h_as.data(), h_as.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_w_fp8[r], h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_w_sc[r], h_ws.data(), h_ws.size(), cudaMemcpyHostToDevice));

        ds41::z2b::RuntimeBridge::InitSource src{};
        src.layer_id = 0;
        src.kind     = ds41::z2b::Z2bMatrixKind::WoB;
        src.d_weight = d_w_fp8[r];
        src.d_scale  = d_w_sc[r];
        src.N        = static_cast<uint32_t>(kH);
        src.K        = static_cast<uint32_t>(kWobK);
        src.src_cols = static_cast<uint32_t>(kWobK);
        src.col_off  = 0u;

        ds41::z2b::Z2bRuntimeConfig zcfg{};
        zcfg.enabled          = true;
        zcfg.min_free_ram_mib = 0u;
        zcfg.headroom_mib     = 0u;
        zcfg.max_size_ratio   = 0.0;
        CHECK(bridges[r].init_from_sources({src}, 1, r, cl.streams[r], zcfg),
              "Z2B RuntimeBridge init failed rank=%d", r);
    }

    for (int M : {1, 6, 8, 12, 24, 48}) {
        const bool high_m = (M > kRingWormholeLowMMaxM);
        const GpuDirectRingOp op = high_m
            ? GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16
            : GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR;
        const WormholeTxLayout layout = high_m
            ? WormholeTxLayout::WAVE_SUBQ_MAJOR
            : WormholeTxLayout::WAVE_MAJOR;

        // 1. Reference local Z2B wo_b (no Wormhole sink)
        for (int r = 0; r < 4; ++r) {
            CHECK(bridges[r].try_launch_wo_b(
                      0, d_mid_fp8[r], d_mid_sc[r], d_ref_local[r],
                      M, kH, kWobK, 0, /*enable_pdl=*/(M <= 16), cl.streams[r]),
                  "Z2B ref try_launch_wo_b failed rank=%d M=%d", r, M);
        }
        cl.sync_all_streams();
        std::array<std::vector<float>, 4> h_ref;
        for (int r = 0; r < 4; ++r) {
            h_ref[r].resize(static_cast<size_t>(M) * kH);
            CHECK_CUDA(cudaMemcpy(h_ref[r].data(), d_ref_local[r],
                                  h_ref[r].size() * sizeof(float), cudaMemcpyDeviceToHost));
        }

        // 2. Live 4-rank Z2B wo_b with WormholeEpilogueSink
        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaMemsetAsync(d_wh_out[r], 0, static_cast<size_t>(M) * kH * sizeof(float), cl.streams[r]));
            launch_ring_wormhole_begin_op(
                cl.allocs[r].control_dev(), cl.allocs[r].dev_state(),
                op, M, kRingFlagDefault, cl.streams[r], false);

            WormholeEpilogueSink sink{};
            sink.ring_ctrl = cl.allocs[r].control_dev();
            sink.ring_ds   = cl.allocs[r].dev_state();
            sink.wave_sync = cl.d_wave_sync[r];
            sink.tx_layout = layout;

            CHECK(bridges[r].try_launch_wo_b(
                      0, d_mid_fp8[r], d_mid_sc[r], d_wh_out[r],
                      M, kH, kWobK, 0, /*enable_pdl=*/(M <= 16), cl.streams[r], sink),
                  "Z2B Wormhole try_launch_wo_b failed rank=%d M=%d", r, M);
        }
        for (int r = 0; r < 4; ++r) {
            launch_ring_wormhole_wait_and_unpack(
                cl.allocs[r].control_dev(), cl.allocs[r].dev_state(),
                nullptr, d_wh_out[r], M, cl.streams[r], 0ull, /*use_pdl=*/(M <= 16));
        }
        cl.sync_all_streams();
        cl.verify_healthy_and_drained("Test6-Z2B");

        std::vector<float> h_got(static_cast<size_t>(M) * kH);
        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaMemcpy(h_got.data(), d_wh_out[r],
                                  h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_got.size(); ++i) {
                const float ref_f32 = ref_sum4_f32(h_ref[0][i], h_ref[1][i], h_ref[2][i], h_ref[3][i]);
                if (!high_m) {
                    CHECK(f32_bits(h_got[i]) == f32_bits(ref_f32),
                          "Z2B wo_b Low-M bit diff rank=%d M=%d idx=%zu", r, M, i);
                } else {
                    const uint32_t exp_bits = static_cast<uint32_t>(float_to_bf16_rn_host(ref_f32)) << 16;
                    CHECK(f32_bits(h_got[i]) == exp_bits,
                          "Z2B wo_b High-M bit diff rank=%d M=%d idx=%zu", r, M, i);
                }
            }
        }
    }

    for (int r = 0; r < 4; ++r) {
        bridges[r].destroy();
        cudaFree(d_mid_fp8[r]); cudaFree(d_mid_sc[r]);
        cudaFree(d_w_fp8[r]);   cudaFree(d_w_sc[r]);
        cudaFree(d_ref_local[r]); cudaFree(d_wh_out[r]);
    }
    std::printf("[PASS] Test 6: Z2B-MXFP8 try_launch_wo_b (seq16 + wide_allwarp) + Unified Wormhole (M=1,6,8,12,24,48: 0 BIT DIFFS across all 4 ranks!)\n");
}

} // namespace

int main() {
    int dev_cnt = 0;
    CHECK_CUDA(cudaGetDeviceCount(&dev_cnt));
    CHECK(dev_cnt >= 1, "No CUDA GPU found");
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Pass 15Q Unified Wormhole RoCE GB10 GPU + Grace C2C Verification ===\n");
    std::printf("[GPU] %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    LiveRing4Cluster cl;
    cl.init();

    test_wob_p12_wormhole_exact(cl);

    std::array<SyntheticMoeW2Fixture, 4> moe;
    for (int r = 0; r < 4; ++r) moe[r].init(3000u + static_cast<uint32_t>(r));

    test_moe_w2_and_shared_wave_exact(cl, moe);
    test_fused_mhc_epilogue_wormhole_exact(cl);
    test_cuda_graph_220_replays(cl, moe);
    test_z2b_wob_wormhole_exact(cl);
    test_wave_overlap_latency_measurement(cl, moe);

    for (int r = 0; r < 4; ++r) moe[r].destroy();
    cl.destroy();
    std::printf("ALL PASS 15Q GB10 GPU + GRACE C2C + CUDA GRAPH VERIFICATION TESTS PASSED (0 BIT DIFFS, 0 DEADLOCKS, 0 FAULTS)!\n");
    return 0;
}
