// ============================================================================
// tests/test_p17d_direct_mr_lpt_gpu.cu — Pass 17D Live GB10 (sm_121a) + Grace
//   C2C 4-Rank Direct-MR 0-ULP Parity, 200-Step CUDA Graph Replay, and
//   Cold-L2 40-Layer Silicon Benchmark Suite
//
// Build on spark-02 (CUDA 13+ sm_121a):
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude \
//     -DDS41_CUDA_MALLOC_SLAB=1 -DDS41_USE_CUDART=1 \
//     tests/test_p17d_direct_mr_lpt_gpu.cu src/gpu_direct_ring.cpp -lcuda -lpthread \
//     -o build/test_p17d_direct_mr_lpt_gpu
// ============================================================================

#include "ds41_config.h"
#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_pack.h"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_sharded_reads.cuh"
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
using namespace ds41::decode_moe_lpt;

constexpr int kH      = kHiddenSize;      // 5120
constexpr int kI      = kMoeInterPerRank; // 576
constexpr int kWobK   = 2048;             // wo_b K per rank
constexpr int kSMs    = 48;
constexpr int kQrLoc  = kQLoraRank / 4;   // 320
constexpr int kKvLoc  = kHeadDim / 4;     // 128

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

inline float bf16_to_float_host(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ============================================================================
// L2 Cold-Flush Helper (32 MiB > GB10's 24 MiB L2)
// ============================================================================
__global__ void l2_flush_kernel(uint4* buf, size_t n_u4, uint32_t salt) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = salt;
    for (size_t i = tid; i < n_u4; i += stride) {
        uint4 v = buf[i];
        acc ^= v.x + v.y + v.z + v.w;
        buf[i] = make_uint4(acc, acc + 1u, acc + 2u, acc + 3u);
    }
}

// ============================================================================
// 4-Rank Direct-MR Loopback Fabric over Real CU_MEM_HOST_NUMA Slabs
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
        if (src_rank < 0 || src_rank >= 4 || dst_rank < 0 || dst_rank >= 4 ||
            src_rank == dst_rank || rail >= 2u) {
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
        uint32_t rail, size_t local_off, size_t remote_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        return fabric_.post_write_with_flag(
            self_rank_, peer_rank_, rail, local_off, remote_off, data_bytes,
            remote_flag_off, flag_val, wr_id);
    }

    int poll_direct_send_cq(uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
        return fabric_.poll_send_cq(self_rank_, peer_rank_, rail, wr_ids_out, max_cqes);
    }

private:
    GpuDirectMrLoopbackFabric& fabric_;
    int self_rank_ = 0;
    int peer_rank_ = 0;
    size_t cap_bytes_ = 0u;
};

struct LiveRing4Cluster {
    static constexpr size_t kSlotTxBytes  = 2u * 1024u * 1024u;
    static constexpr size_t kSlotRxBytes  = 1u * 1024u * 1024u;
    static constexpr size_t kSlotAuxBytes = 512u * 1024u;

    GpuDirectMrLoopbackFabric fabric;
    std::array<GpuDirectRingAllocator, 4> allocs;
    std::array<GpuDirectRingProxy, 4> proxies;
    std::array<std::array<std::unique_ptr<MockGpuDirectMrLink>, 3>, 4> links;
    std::array<RdmaDirect4MeshT<MockGpuDirectMrLink>, 4> meshes;
    std::array<cudaStream_t, 4> streams{};
    std::array<WormholeSharedWaveSync*, 4> d_wave_sync{};

    void init() {
        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
            CHECK_CUDA(cudaMalloc(&d_wave_sync[r], sizeof(WormholeSharedWaveSync)));
            CHECK_CUDA(cudaMemset(d_wave_sync[r], 0, sizeof(WormholeSharedWaveSync)));

            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r;
            scfg.world_size = 4;
            scfg.slot_tx_bytes = kSlotTxBytes;
            scfg.slot_rx_bytes = kSlotRxBytes;
            scfg.slot_aux_bytes = kSlotAuxBytes;
            scfg.prefer_cu_mem_host_numa = true;
            scfg.allow_cuda_mapped_fallback = true;
            scfg.allow_posix_fallback = false;
            CHECK(allocs[r].allocate_ring_slab(scfg), "allocate_ring_slab failed rank=%d", r);
            fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        }
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                links[r][k] = std::make_unique<MockGpuDirectMrLink>(
                    fabric, r, ring_peer_rank(r, k), kSlotRxBytes);
            }
            CHECK(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()),
                  "mesh init failed rank=%d", r);
            meshes[r].set_direct_mr_enabled(true);

            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r;
            pcfg.world_size = 4;
            pcfg.pin_cpu = -1;
            pcfg.rsbal_enabled = true;
            pcfg.rsbal_min_bytes = kGpuDirectRingRsbalMinBytes; // 24 KiB!
            pcfg.inline_max_bytes = kGpuDirectRingInlineMaxBytes;
            pcfg.pairwise_min_bytes = 4096u;
            pcfg.enable_direct_mr = true;
            pcfg.idle_spin_ns = 1000000ull;
            CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg),
                  "proxy start failed rank=%d", r);
            CHECK(proxies[r].direct_mr_active(), "direct_mr_active must be true rank=%d", r);
        }
    }

    void sync_all_streams(const char* tag = "") {
        for (int r = 0; r < 4; ++r) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        bool any_fault = false;
        for (int r = 0; r < 4; ++r) {
            if (ring_host_load_acquire_u32(&allocs[r].control_host()->fault) != 0u) any_fault = true;
        }
        if (any_fault) {
            for (int r = 0; r < 4; ++r) {
                auto* c = allocs[r].control_host();
                const uint32_t flt = ring_host_load_acquire_u32(&c->fault);
                GpuRingDevState h_ds{};
                (void)cudaMemcpy(&h_ds, allocs[r].dev_state(), sizeof(h_ds), cudaMemcpyDeviceToHost);
                std::fprintf(stderr,
                    "[DIAG %s] rank=%d fault=%u gpu_seq=%llu ds_seq=%llu ds_flt=%u ds_cred=%llu "
                    "s0(op=%u rdy=%llu snd=%llu cpu=%llu st=%u) "
                    "s1(op=%u rdy=%llu snd=%llu cpu=%llu st=%u) "
                    "s2(op=%u rdy=%llu snd=%llu cpu=%llu st=%u)\n",
                    tag, r, flt,
                    static_cast<unsigned long long>(c->gpu_seq_counter),
                    static_cast<unsigned long long>(h_ds.gpu_seq_counter),
                    h_ds.fault_cached,
                    static_cast<unsigned long long>(h_ds.direct_mr_credit_seq),
                    static_cast<unsigned>(c->slots[0].op),
                    static_cast<unsigned long long>(c->slots[0].gpu_ready_seq),
                    static_cast<unsigned long long>(c->slots[0].send_done_seq),
                    static_cast<unsigned long long>(c->slots[0].cpu_done_seq),
                    c->slots[0].status,
                    static_cast<unsigned>(c->slots[1].op),
                    static_cast<unsigned long long>(c->slots[1].gpu_ready_seq),
                    static_cast<unsigned long long>(c->slots[1].send_done_seq),
                    static_cast<unsigned long long>(c->slots[1].cpu_done_seq),
                    c->slots[1].status,
                    static_cast<unsigned>(c->slots[2].op),
                    static_cast<unsigned long long>(c->slots[2].gpu_ready_seq),
                    static_cast<unsigned long long>(c->slots[2].send_done_seq),
                    static_cast<unsigned long long>(c->slots[2].cpu_done_seq),
                    c->slots[2].status);
            }
            CHECK(!any_fault, "ring fault != 0 tag=%s", tag);
        }
    }

    void destroy() {
        for (int r = 0; r < 4; ++r) proxies[r].stop();
        for (int r = 0; r < 4; ++r) {
            if (d_wave_sync[r]) cudaFree(d_wave_sync[r]);
            if (streams[r]) cudaStreamDestroy(streams[r]);
            allocs[r].release();
        }
    }
};

// ============================================================================
// Synthetic MXFP8 / MXFP4 / Zipf CSR Fixtures (matches test_p16f_lpt_moe_gpu)
// ============================================================================
void fill_random_mxfp8(std::vector<uint8_t>& fp8, std::vector<uint8_t>& sc, uint32_t seed) {
    std::mt19937 rng(seed);
    for (auto& b : fp8) {
        uint8_t v = static_cast<uint8_t>(rng() & 0xFFu);
        if ((v & 0x7Fu) >= 0x78u) v = static_cast<uint8_t>((v & 0x80u) | 0x38u);
        b = v;
    }
    for (auto& s : sc) s = static_cast<uint8_t>(122u + (rng() % 9u));
}

struct PackedHybridScales {
    std::vector<uint8_t>  blob;
    std::vector<uint32_t> offs;
};

PackedHybridScales pack_hybrid_scales(int rows, int k_blks, uint32_t seed) {
    std::mt19937 rng(seed);
    PackedHybridScales out;
    out.offs.resize(static_cast<size_t>(rows));
    out.blob.reserve(static_cast<size_t>(rows) * (2u + static_cast<size_t>((k_blks + 3) / 4)));
    for (int r = 0; r < rows; ++r) {
        out.offs[static_cast<size_t>(r)] = static_cast<uint32_t>(out.blob.size());
        uint32_t roll = rng() % 100u;
        uint8_t base = static_cast<uint8_t>(122u + (rng() % 8u));
        if (roll < 80u) {
            out.blob.push_back(1u);
            out.blob.push_back(base);
            int nb = (k_blks + 7) / 8;
            for (int b = 0; b < nb; ++b) out.blob.push_back(static_cast<uint8_t>(rng() & 0xFFu));
        } else if (roll < 99u) {
            out.blob.push_back(2u);
            out.blob.push_back(base);
            int nb = (k_blks + 3) / 4;
            for (int b = 0; b < nb; ++b) out.blob.push_back(static_cast<uint8_t>(rng() & 0xFFu));
        } else {
            out.blob.push_back(0u);
            for (int kb = 0; kb < k_blks; ++kb) out.blob.push_back(static_cast<uint8_t>(120u + (rng() % 12u)));
        }
    }
    return out;
}

struct CsrRouting {
    int M = 0;
    int E_act = 0;
    std::vector<int32_t> active_exp;
    std::vector<int32_t> expert_offs;
    std::vector<int32_t> expert_rows;
    std::vector<float>   pair_rw;
    std::vector<uint8_t> pair_slot;
};

// Realistic Zipf routing where token 0 has identical experts across all M (for BINV=1 check!)
CsrRouting build_zipf_routing(int M, int E_pool, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<double> cdf(static_cast<size_t>(E_pool));
    double sum = 0.0;
    for (int i = 0; i < E_pool; ++i) {
        sum += 1.0 / std::pow(static_cast<double>(i + 1), 1.05);
        cdf[static_cast<size_t>(i)] = sum;
    }
    for (auto& v : cdf) v /= sum;

    // Shuffle expert IDs so heavy experts aren't all at 0..k
    std::vector<int> perm(static_cast<size_t>(E_pool));
    for (int i = 0; i < E_pool; ++i) perm[static_cast<size_t>(i)] = i;
    std::shuffle(perm.begin(), perm.end(), std::mt19937(777u));

    std::vector<std::vector<int>> tok_eids(static_cast<size_t>(M));
    std::vector<std::vector<float>> tok_rws(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
        // Deterministic token-0 routing independent of M -> enables exact BINV=1 check!
        std::mt19937 trng(seed + static_cast<uint32_t>(m) * 9973u);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<int> chosen;
        while (static_cast<int>(chosen.size()) < kTopK) {
            double u = u01(trng);
            int idx = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
            if (idx >= E_pool) idx = E_pool - 1;
            int e = perm[static_cast<size_t>(idx)];
            if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) chosen.push_back(e);
        }
        std::sort(chosen.begin(), chosen.end());
        tok_eids[static_cast<size_t>(m)] = chosen;
        tok_rws[static_cast<size_t>(m)].resize(kTopK);
        float wsum = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
            tok_rws[static_cast<size_t>(m)][static_cast<size_t>(k)] = 0.05f + 0.3f * static_cast<float>(u01(trng));
            wsum += tok_rws[static_cast<size_t>(m)][static_cast<size_t>(k)];
        }
        for (int k = 0; k < kTopK; ++k) tok_rws[static_cast<size_t>(m)][static_cast<size_t>(k)] /= wsum;
    }

    std::vector<int> cnt(static_cast<size_t>(E_pool), 0);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < kTopK; ++k) ++cnt[static_cast<size_t>(tok_eids[static_cast<size_t>(m)][static_cast<size_t>(k)])];

    CsrRouting r;
    r.M = M;
    std::vector<int> e_to_ei(static_cast<size_t>(E_pool), -1);
    r.expert_offs.push_back(0);
    for (int e = 0; e < E_pool; ++e) {
        if (cnt[static_cast<size_t>(e)] > 0) {
            e_to_ei[static_cast<size_t>(e)] = static_cast<int>(r.active_exp.size());
            r.active_exp.push_back(e);
            r.expert_offs.push_back(r.expert_offs.back() + cnt[static_cast<size_t>(e)]);
        }
    }
    r.E_act = static_cast<int>(r.active_exp.size());
    r.expert_rows.resize(static_cast<size_t>(M * kTopK));
    r.pair_rw.resize(static_cast<size_t>(M * kTopK));
    r.pair_slot.resize(static_cast<size_t>(M * kTopK));
    std::vector<int> cur(static_cast<size_t>(r.E_act));
    for (int ei = 0; ei < r.E_act; ++ei) cur[static_cast<size_t>(ei)] = r.expert_offs[static_cast<size_t>(ei)];
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < kTopK; ++k) {
            int ei = e_to_ei[static_cast<size_t>(tok_eids[static_cast<size_t>(m)][static_cast<size_t>(k)])];
            int p = cur[static_cast<size_t>(ei)]++;
            r.expert_rows[static_cast<size_t>(p)] = m;
            r.pair_rw[static_cast<size_t>(p)] = tok_rws[static_cast<size_t>(m)][static_cast<size_t>(k)];
            r.pair_slot[static_cast<size_t>(p)] = static_cast<uint8_t>(k);
        }
    }
    return r;
}

// Shared synthetic MoE + mHC fixture across 4 ranks
struct MoeRankFixture {
    static constexpr int kMaxM = 32;
    static constexpr int kE    = 64; // Pool of 64 distinct MXFP4 experts (fits comfortably in RAM for 4 ranks!)

    uint8_t*  d_act_fp8 = nullptr;
    uint8_t*  d_act_sc  = nullptr;
    float*    d_shared_out = nullptr;
    float*    d_pair_out   = nullptr;
    float*    d_moe_out    = nullptr;
    float*    d_moe_out_ref = nullptr;
    uint8_t*  d_moe_act_fp8 = nullptr;
    uint8_t*  d_moe_act_sc  = nullptr;
    uint32_t* d_ticket      = nullptr;
    uint32_t* d_lpt_state   = nullptr;
    uint32_t* d_work_ctr    = nullptr;

    int32_t* d_expert_rows = nullptr;
    float*   d_pair_rw     = nullptr;
    uint8_t* d_pair_slot   = nullptr;
    int32_t* d_expert_offs = nullptr;
    int32_t* d_active_exp  = nullptr;
    int32_t* d_num_active  = nullptr;

    // Pointer tables for E experts
    const uint8_t**  d_w1_ptrs = nullptr;
    const uint8_t**  d_s1_ptrs = nullptr;
    const uint32_t** d_s1_offs = nullptr;
    const uint8_t**  d_w3_ptrs = nullptr;
    const uint8_t**  d_s3_ptrs = nullptr;
    const uint32_t** d_s3_offs = nullptr;
    const uint8_t**  d_w2_ptrs = nullptr;
    const uint8_t**  d_s2_ptrs = nullptr;
    const uint32_t** d_s2_offs = nullptr;
    std::vector<void*> owned_allocs;

    // Fused mHC Epilogue buffers
    __nv_bfloat16* d_h4_in = nullptr;
    float*         d_hc_post = nullptr;
    float*         d_hc_comb = nullptr;
    float*         d_next_pre_mix = nullptr;
    __nv_bfloat16* d_next_norm_w = nullptr;
    __nv_bfloat16* d_h4_out = nullptr;
    float*         d_out_rsqrt = nullptr;
    __nv_bfloat16* d_x_out = nullptr;
    uint8_t*       d_ep_fp8 = nullptr;
    uint8_t*       d_ep_sc = nullptr;
    ds41::pdl_epilogue::PdlEpilogueScratch* d_pdl_scratch = nullptr;

    void init(int rank) {
        auto alloc_d = [&](void** p, size_t bytes) {
            CHECK_CUDA(cudaMalloc(p, bytes));
            owned_allocs.push_back(*p);
        };
        alloc_d(reinterpret_cast<void**>(&d_act_fp8), static_cast<size_t>(kMaxM) * kH);
        alloc_d(reinterpret_cast<void**>(&d_act_sc), static_cast<size_t>(kMaxM) * (kH / 32));
        alloc_d(reinterpret_cast<void**>(&d_shared_out), static_cast<size_t>(kMaxM) * kH * sizeof(float));
        alloc_d(reinterpret_cast<void**>(&d_pair_out), static_cast<size_t>(kMaxM * kTopK) * kH * sizeof(float));
        alloc_d(reinterpret_cast<void**>(&d_moe_out), static_cast<size_t>(kMaxM) * kH * sizeof(float));
        alloc_d(reinterpret_cast<void**>(&d_moe_out_ref), static_cast<size_t>(kMaxM) * kH * sizeof(float));
        alloc_d(reinterpret_cast<void**>(&d_moe_act_fp8), static_cast<size_t>(kMaxM * kTopK) * kI);
        alloc_d(reinterpret_cast<void**>(&d_moe_act_sc), static_cast<size_t>(kMaxM * kTopK) * (kI / 32));
        alloc_d(reinterpret_cast<void**>(&d_ticket), static_cast<size_t>(kMaxM) * (kH / 64) * sizeof(uint32_t));
        alloc_d(reinterpret_cast<void**>(&d_lpt_state), static_cast<size_t>(kLptStateU32Count) * sizeof(uint32_t));
        alloc_d(reinterpret_cast<void**>(&d_work_ctr), 4u * sizeof(uint32_t));
        CHECK_CUDA(cudaMemset(d_ticket, 0, static_cast<size_t>(kMaxM) * (kH / 64) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_lpt_state, 0, static_cast<size_t>(kLptStateU32Count) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_work_ctr, 0, 4u * sizeof(uint32_t)));

        alloc_d(reinterpret_cast<void**>(&d_expert_rows), static_cast<size_t>(kMaxM * kTopK) * sizeof(int32_t));
        alloc_d(reinterpret_cast<void**>(&d_pair_rw), static_cast<size_t>(kMaxM * kTopK) * sizeof(float));
        alloc_d(reinterpret_cast<void**>(&d_pair_slot), static_cast<size_t>(kMaxM * kTopK));
        alloc_d(reinterpret_cast<void**>(&d_expert_offs), static_cast<size_t>(kE + 1) * sizeof(int32_t));
        alloc_d(reinterpret_cast<void**>(&d_active_exp), static_cast<size_t>(kE) * sizeof(int32_t));
        alloc_d(reinterpret_cast<void**>(&d_num_active), sizeof(int32_t));

        // Deterministic activations (token 0 identical across M!)
        std::vector<uint8_t> h_a(static_cast<size_t>(kMaxM) * kH);
        std::vector<uint8_t> h_as(static_cast<size_t>(kMaxM) * (kH / 32));
        fill_random_mxfp8(h_a, h_as, 1001u); // Same input x across all 4 ranks (TP4)!
        CHECK_CUDA(cudaMemcpy(d_act_fp8, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_act_sc, h_as.data(), h_as.size(), cudaMemcpyHostToDevice));

        std::mt19937 rng(2000u + static_cast<uint32_t>(rank) * 37u);
        std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
        std::vector<float> h_sh(static_cast<size_t>(kMaxM) * kH);
        for (auto& v : h_sh) v = fdist(rng);
        CHECK_CUDA(cudaMemcpy(d_shared_out, h_sh.data(), h_sh.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Allocate kE experts (contiguous weight slabs per rank)
        const size_t w1_e_bytes = static_cast<size_t>(kI) * (kH / 2);
        const size_t w2_e_bytes = static_cast<size_t>(kH) * (kI / 2);
        uint8_t *w1_slab = nullptr, *w3_slab = nullptr, *w2_slab = nullptr;
        alloc_d(reinterpret_cast<void**>(&w1_slab), static_cast<size_t>(kE) * w1_e_bytes);
        alloc_d(reinterpret_cast<void**>(&w3_slab), static_cast<size_t>(kE) * w1_e_bytes);
        alloc_d(reinterpret_cast<void**>(&w2_slab), static_cast<size_t>(kE) * w2_e_bytes);

        std::vector<uint8_t> h_w1(w1_e_bytes), h_w3(w1_e_bytes), h_w2(w2_e_bytes);
        std::vector<const uint8_t*>  hw1p(kE), hw3p(kE), hw2p(kE);
        std::vector<const uint8_t*>  hs1p(kE), hs3p(kE), hs2p(kE);
        std::vector<const uint32_t*> ho1p(kE), ho3p(kE), ho2p(kE);

        // Reuse 8 distinct random weight/scale patterns tiled across kE for fast init (still distinct DRAM addresses!)
        for (int e = 0; e < kE; ++e) {
            if (e < 8) {
                std::mt19937 erng(5000u + static_cast<uint32_t>(rank) * 1000u + static_cast<uint32_t>(e));
                for (auto& b : h_w1) b = static_cast<uint8_t>(erng() & 0xFFu);
                for (auto& b : h_w3) b = static_cast<uint8_t>(erng() & 0xFFu);
                for (auto& b : h_w2) b = static_cast<uint8_t>(erng() & 0xFFu);
            }
            CHECK_CUDA(cudaMemcpy(w1_slab + static_cast<size_t>(e) * w1_e_bytes, h_w1.data(), w1_e_bytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(w3_slab + static_cast<size_t>(e) * w1_e_bytes, h_w3.data(), w1_e_bytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(w2_slab + static_cast<size_t>(e) * w2_e_bytes, h_w2.data(), w2_e_bytes, cudaMemcpyHostToDevice));
            hw1p[e] = w1_slab + static_cast<size_t>(e) * w1_e_bytes;
            hw3p[e] = w3_slab + static_cast<size_t>(e) * w1_e_bytes;
            hw2p[e] = w2_slab + static_cast<size_t>(e) * w2_e_bytes;

            auto s1 = pack_hybrid_scales(kI, kH / 32, 6000u + static_cast<uint32_t>(rank) * 100u + static_cast<uint32_t>(e));
            auto s3 = pack_hybrid_scales(kI, kH / 32, 7000u + static_cast<uint32_t>(rank) * 100u + static_cast<uint32_t>(e));
            auto s2 = pack_hybrid_scales(kH, kI / 32, 8000u + static_cast<uint32_t>(rank) * 100u + static_cast<uint32_t>(e));
            uint8_t *ds1 = nullptr, *ds3 = nullptr, *ds2 = nullptr;
            uint32_t *do1 = nullptr, *do3 = nullptr, *do2 = nullptr;
            alloc_d(reinterpret_cast<void**>(&ds1), s1.blob.size());
            alloc_d(reinterpret_cast<void**>(&do1), s1.offs.size() * sizeof(uint32_t));
            alloc_d(reinterpret_cast<void**>(&ds3), s3.blob.size());
            alloc_d(reinterpret_cast<void**>(&do3), s3.offs.size() * sizeof(uint32_t));
            alloc_d(reinterpret_cast<void**>(&ds2), s2.blob.size());
            alloc_d(reinterpret_cast<void**>(&do2), s2.offs.size() * sizeof(uint32_t));
            CHECK_CUDA(cudaMemcpy(ds1, s1.blob.data(), s1.blob.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(do1, s1.offs.data(), s1.offs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(ds3, s3.blob.data(), s3.blob.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(do3, s3.offs.data(), s3.offs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(ds2, s2.blob.data(), s2.blob.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(do2, s2.offs.data(), s2.offs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            hs1p[e] = ds1; ho1p[e] = do1;
            hs3p[e] = ds3; ho3p[e] = do3;
            hs2p[e] = ds2; ho2p[e] = do2;
        }
        auto copy_tbl = [&](auto** dst, const auto& vec) {
            alloc_d(reinterpret_cast<void**>(dst), vec.size() * sizeof(vec[0]));
            CHECK_CUDA(cudaMemcpy(*dst, vec.data(), vec.size() * sizeof(vec[0]), cudaMemcpyHostToDevice));
        };
        copy_tbl(&d_w1_ptrs, hw1p); copy_tbl(&d_s1_ptrs, hs1p); copy_tbl(&d_s1_offs, ho1p);
        copy_tbl(&d_w3_ptrs, hw3p); copy_tbl(&d_s3_ptrs, hs3p); copy_tbl(&d_s3_offs, ho3p);
        copy_tbl(&d_w2_ptrs, hw2p); copy_tbl(&d_s2_ptrs, hs2p); copy_tbl(&d_s2_offs, ho2p);

        // mHC epilogue fixtures (replicated across all 4 ranks!)
        alloc_d(reinterpret_cast<void**>(&d_h4_in), static_cast<size_t>(kMaxM) * 4u * kH * sizeof(__nv_bfloat16));
        alloc_d(reinterpret_cast<void**>(&d_hc_post), static_cast<size_t>(kMaxM) * 4u * sizeof(float));
        alloc_d(reinterpret_cast<void**>(&d_hc_comb), static_cast<size_t>(kMaxM) * 16u * sizeof(float));
        alloc_d(reinterpret_cast<void**>(&d_next_pre_mix), static_cast<size_t>(kMaxM) * 4u * sizeof(float));
        alloc_d(reinterpret_cast<void**>(&d_next_norm_w), static_cast<size_t>(kH) * sizeof(__nv_bfloat16));
        alloc_d(reinterpret_cast<void**>(&d_h4_out), static_cast<size_t>(kMaxM) * 4u * kH * sizeof(__nv_bfloat16));
        alloc_d(reinterpret_cast<void**>(&d_out_rsqrt), static_cast<size_t>(kMaxM) * sizeof(float));
        alloc_d(reinterpret_cast<void**>(&d_x_out), static_cast<size_t>(kMaxM) * kH * sizeof(__nv_bfloat16));
        alloc_d(reinterpret_cast<void**>(&d_ep_fp8), static_cast<size_t>(kMaxM) * kH);
        alloc_d(reinterpret_cast<void**>(&d_ep_sc), static_cast<size_t>(kMaxM) * (kH / 32));
        alloc_d(reinterpret_cast<void**>(&d_pdl_scratch), sizeof(ds41::pdl_epilogue::PdlEpilogueScratch));
        CHECK_CUDA(cudaMemset(d_pdl_scratch, 0, sizeof(ds41::pdl_epilogue::PdlEpilogueScratch)));

        std::mt19937 mrng(9999u);
        std::uniform_real_distribution<float> md(-0.5f, 0.5f);
        std::vector<uint16_t> h_h4(static_cast<size_t>(kMaxM) * 4u * kH);
        for (auto& v : h_h4) v = float_to_bf16_rn_host(md(mrng));
        std::vector<float> h_post(static_cast<size_t>(kMaxM) * 4u);
        std::vector<float> h_comb(static_cast<size_t>(kMaxM) * 16u);
        std::vector<float> h_pm(static_cast<size_t>(kMaxM) * 4u);
        for (auto& v : h_post) v = 0.2f + 0.1f * md(mrng);
        for (auto& v : h_comb) v = 0.25f + 0.05f * md(mrng);
        for (auto& v : h_pm)   v = 0.25f + 0.05f * md(mrng);
        std::vector<uint16_t> h_nw(kH);
        for (auto& v : h_nw) v = float_to_bf16_rn_host(1.0f + 0.1f * md(mrng));
        CHECK_CUDA(cudaMemcpy(d_h4_in, h_h4.data(), h_h4.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_hc_post, h_post.data(), h_post.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_hc_comb, h_comb.data(), h_comb.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_next_pre_mix, h_pm.data(), h_pm.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_next_norm_w, h_nw.data(), h_nw.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }

    void upload_routing(const CsrRouting& csr, cudaStream_t stream) {
        CHECK_CUDA(cudaMemcpyAsync(d_expert_rows, csr.expert_rows.data(), csr.expert_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_pair_rw, csr.pair_rw.data(), csr.pair_rw.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_pair_slot, csr.pair_slot.data(), csr.pair_slot.size(), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_expert_offs, csr.expert_offs.data(), csr.expert_offs.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_active_exp, csr.active_exp.data(), csr.active_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_num_active, &csr.E_act, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }

    void destroy() {
        for (void* p : owned_allocs) cudaFree(p);
        owned_allocs.clear();
    }
};

// ============================================================================
// TEST 1: Part 17D-A — 1-Wave Direct-MR LPT-1K (`M = 4,6,7,8,12,16,24,32`)
//   Verifies 0-ULP bit-exact parity vs stage+signal baseline AND BINV=1!
// ============================================================================
void test_part17d_a_lpt_1wave(LiveRing4Cluster& cl, std::array<MoeRankFixture, 4>& fx, bool split) {
    std::printf("[TEST 1] Part 17D-A: 1-Wave Direct-MR LPT-1K (M=4,6,7,8,12,16,24,32 | 6th-arriver & ticket-5 | BINV=1)\n");
    std::vector<uint16_t> tok0_ref_h4;
    std::vector<uint8_t>  tok0_ref_fp8;

    for (int M : {4, 6, 7, 8, 12, 16, 24, 32}) {
        const CsrRouting csr = build_zipf_routing(M, MoeRankFixture::kE, 1701u);
        const size_t num_elems = static_cast<size_t>(M) * kH;
        const uint32_t flags = kRingFlagRsbalDualRail | kRingFlagInlineHint;

        // Test BOTH RS_F32_AG_BF16_2ROUND (production for M>=4) AND ALLREDUCE_F32_1HOP (at M=4, 16)
        const std::vector<bool> modes = (M == 4 || M == 16) ? std::vector<bool>{true, false} : std::vector<bool>{true};
        for (bool use_rsag : modes) {
            const GpuDirectRingOp op = use_rsag
                ? GpuDirectRingOp::RS_F32_AG_BF16_2ROUND
                : GpuDirectRingOp::ALLREDUCE_F32_1HOP;

            // --- A. Baseline: LPT-1K -> stage+signal -> wait + fused mHC epilogue (or unpack) ---
            // Two-phase submit across 4 streams on 1 physical GPU prevents single-GPU workqueue serialization!
            for (int r = 0; r < 4; ++r) {
                fx[r].upload_routing(csr, cl.streams[r]);
                launch_decode_moe_lpt_fused(
                    fx[r].d_act_fp8, fx[r].d_act_sc,
                    fx[r].d_expert_rows, fx[r].d_pair_rw, fx[r].d_pair_slot,
                    fx[r].d_expert_offs, fx[r].d_active_exp, fx[r].d_num_active,
                    fx[r].d_w1_ptrs, fx[r].d_s1_ptrs, fx[r].d_s1_offs,
                    fx[r].d_w3_ptrs, fx[r].d_s3_ptrs, fx[r].d_s3_offs,
                    fx[r].d_w2_ptrs, fx[r].d_s2_ptrs, fx[r].d_s2_offs,
                    fx[r].d_moe_act_fp8, fx[r].d_moe_act_sc,
                    fx[r].d_shared_out, fx[r].d_pair_out, fx[r].d_moe_out_ref,
                    fx[r].d_ticket, fx[r].d_lpt_state, M, kH, kI, kSMs, cl.streams[r]);

                auto* ctrl = cl.allocs[r].control_dev();
                auto* ds   = cl.allocs[r].dev_state();
                ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, cl.streams[r]>>>(ctrl, ds);
                ds41_ring_stage_tx_f32_kernel<<<32, 256, 0, cl.streams[r]>>>(ctrl, fx[r].d_moe_out_ref, num_elems, ds);
                ds41_ring_signal_ready_kernel<<<1, 1, 0, cl.streams[r]>>>(
                    ctrl, op, num_elems, static_cast<uint32_t>(sizeof(float)), flags, ds);
            }
            for (int r = 0; r < 4; ++r) CHECK_CUDA(cudaStreamSynchronize(cl.streams[r]));
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = cl.allocs[r].control_dev();
                auto* ds   = cl.allocs[r].dev_state();
                if (use_rsag) {
                    ds41_ring_wait_bf16ag_1thread_kernel<<<1, 32, 0, cl.streams[r]>>>(ctrl, num_elems, 40000000u, 0ull, ds);
                    if (M <= ds41::pdl_epilogue::kPdlMaxM) {
                        CHECK_CUDA(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                            true, ctrl, ds, 0ull,
                            fx[r].d_h4_in, fx[r].d_hc_post, fx[r].d_hc_comb, fx[r].d_next_pre_mix, fx[r].d_next_norm_w,
                            fx[r].d_h4_out, fx[r].d_out_rsqrt, fx[r].d_x_out, fx[r].d_ep_fp8, fx[r].d_ep_sc,
                            fx[r].d_pdl_scratch, M, kH, kRmsNormEps, cl.streams[r]));
                    } else {
                        ds41_ring_unpack_bf16ag_vec_kernel<<<32, 256, 0, cl.streams[r]>>>(
                            ctrl, fx[r].d_moe_out_ref, nullptr, num_elems, 0ull, ds);
                    }
                } else {
                    ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, cl.streams[r]>>>(
                        ctrl, num_elems * sizeof(float), 40000000u, 0ull, ds);
                    if (M <= ds41::pdl_epilogue::kPdlMaxM) {
                        CHECK_CUDA(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                            true, ctrl, ds, 0ull, nullptr,
                            fx[r].d_h4_in, fx[r].d_hc_post, fx[r].d_hc_comb, fx[r].d_next_pre_mix, fx[r].d_next_norm_w,
                            fx[r].d_h4_out, fx[r].d_out_rsqrt, fx[r].d_x_out, fx[r].d_ep_fp8, fx[r].d_ep_sc,
                            fx[r].d_pdl_scratch, M, kH, kRmsNormEps, cl.streams[r]));
                    } else {
                        ds41_ring_reduce4_f32_vec_kernel<<<32, 256, 0, cl.streams[r]>>>(
                            ctrl, fx[r].d_moe_out_ref, nullptr, num_elems, 0ull, ds, nullptr);
                    }
                }
            }
            cl.sync_all_streams("T1_A_base");
            std::vector<uint16_t> ref_h4(static_cast<size_t>(M) * 4u * kH);
            std::vector<uint8_t>  ref_fp8(num_elems), ref_sc(num_elems / 32u);
            std::vector<uint32_t> ref_f32(num_elems);
            if (M <= ds41::pdl_epilogue::kPdlMaxM) {
                CHECK_CUDA(cudaMemcpy(ref_h4.data(), fx[0].d_h4_out, ref_h4.size() * 2u, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_fp8.data(), fx[0].d_ep_fp8, ref_fp8.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_sc.data(), fx[0].d_ep_sc, ref_sc.size(), cudaMemcpyDeviceToHost));
            } else {
                CHECK_CUDA(cudaMemcpy(ref_f32.data(), fx[0].d_moe_out_ref, num_elems * 4u, cudaMemcpyDeviceToHost));
            }

            // --- B. Pass 17D-A: Direct-MR 1-Wave LPT-1K (ZERO stage/signal launches!) ---
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = cl.allocs[r].control_dev();
                auto* ds   = cl.allocs[r].dev_state();
                CHECK_CUDA(cudaMemsetAsync(fx[r].d_h4_out, 0, ref_h4.size() * 2u, cl.streams[r]));
                CHECK_CUDA(cudaMemsetAsync(fx[r].d_ep_fp8, 0, ref_fp8.size(), cl.streams[r]));
                CHECK_CUDA(cudaMemsetAsync(fx[r].d_moe_out, 0, num_elems * 4u, cl.streams[r]));

                LptDirectMrSink sink{};
                sink.mode      = LptDirectMrMode::DIRECT_MR_1WAVE;
                sink.ring_ctrl = ctrl;
                sink.ring_ds   = ds;
                sink.op        = op;
                sink.flags     = flags;
                sink.M         = M;
                launch_decode_moe_lpt_ordered(split, [] { return true; },
                    fx[r].d_act_fp8, fx[r].d_act_sc,
                    fx[r].d_expert_rows, fx[r].d_pair_rw, fx[r].d_pair_slot,
                    fx[r].d_expert_offs, fx[r].d_active_exp, fx[r].d_num_active,
                    fx[r].d_w1_ptrs, fx[r].d_s1_ptrs, fx[r].d_s1_offs,
                    fx[r].d_w3_ptrs, fx[r].d_s3_ptrs, fx[r].d_s3_offs,
                    fx[r].d_w2_ptrs, fx[r].d_s2_ptrs, fx[r].d_s2_offs,
                    fx[r].d_moe_act_fp8, fx[r].d_moe_act_sc,
                    fx[r].d_shared_out, fx[r].d_pair_out, fx[r].d_moe_out,
                    fx[r].d_ticket, fx[r].d_lpt_state, M, kH, kI, kSMs, cl.streams[r], -1, nullptr, -1, sink);
            }
            for (int r = 0; r < 4; ++r) CHECK_CUDA(cudaStreamSynchronize(cl.streams[r]));
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = cl.allocs[r].control_dev();
                auto* ds   = cl.allocs[r].dev_state();
                if (use_rsag) {
                    ds41_ring_wait_bf16ag_1thread_kernel<<<1, 32, 0, cl.streams[r]>>>(ctrl, num_elems, 40000000u, 0ull, ds);
                    if (M <= ds41::pdl_epilogue::kPdlMaxM) {
                        CHECK_CUDA(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                            true, ctrl, ds, 0ull,
                            fx[r].d_h4_in, fx[r].d_hc_post, fx[r].d_hc_comb, fx[r].d_next_pre_mix, fx[r].d_next_norm_w,
                            fx[r].d_h4_out, fx[r].d_out_rsqrt, fx[r].d_x_out, fx[r].d_ep_fp8, fx[r].d_ep_sc,
                            fx[r].d_pdl_scratch, M, kH, kRmsNormEps, cl.streams[r]));
                    } else {
                        ds41_ring_unpack_bf16ag_vec_kernel<<<32, 256, 0, cl.streams[r]>>>(
                            ctrl, fx[r].d_moe_out, nullptr, num_elems, 0ull, ds);
                    }
                } else {
                    ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, cl.streams[r]>>>(
                        ctrl, num_elems * sizeof(float), 40000000u, 0ull, ds);
                    if (M <= ds41::pdl_epilogue::kPdlMaxM) {
                        CHECK_CUDA(ds41::pdl_epilogue::launch_ring_reduce4_f32_fused_mhc_epilogue(
                            true, ctrl, ds, 0ull, nullptr,
                            fx[r].d_h4_in, fx[r].d_hc_post, fx[r].d_hc_comb, fx[r].d_next_pre_mix, fx[r].d_next_norm_w,
                            fx[r].d_h4_out, fx[r].d_out_rsqrt, fx[r].d_x_out, fx[r].d_ep_fp8, fx[r].d_ep_sc,
                            fx[r].d_pdl_scratch, M, kH, kRmsNormEps, cl.streams[r]));
                    } else {
                        ds41_ring_reduce4_f32_vec_kernel<<<32, 256, 0, cl.streams[r]>>>(
                            ctrl, fx[r].d_moe_out, nullptr, num_elems, 0ull, ds, nullptr);
                    }
                }
            }
            cl.sync_all_streams("T1_B_17DA");

            // Verify 0-ULP bit-exact parity across ALL 4 ranks!
            for (int r = 0; r < 4; ++r) {
                if (M <= ds41::pdl_epilogue::kPdlMaxM) {
                    std::vector<uint16_t> got_h4(ref_h4.size());
                    std::vector<uint8_t>  got_fp8(ref_fp8.size()), got_sc(ref_sc.size());
                    CHECK_CUDA(cudaMemcpy(got_h4.data(), fx[r].d_h4_out, got_h4.size() * 2u, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(got_fp8.data(), fx[r].d_ep_fp8, got_fp8.size(), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(got_sc.data(), fx[r].d_ep_sc, got_sc.size(), cudaMemcpyDeviceToHost));
                    CHECK(got_h4 == ref_h4, "17D-A LPT h4 mismatch M=%d r=%d rsag=%d", M, r, use_rsag ? 1 : 0);
                    CHECK(got_fp8 == ref_fp8, "17D-A LPT fp8 mismatch M=%d r=%d rsag=%d", M, r, use_rsag ? 1 : 0);
                    CHECK(got_sc == ref_sc, "17D-A LPT sc mismatch M=%d r=%d rsag=%d", M, r, use_rsag ? 1 : 0);
                    if (use_rsag && r == 0) {
                        std::vector<uint16_t> t0_h4(got_h4.begin(), got_h4.begin() + 4 * kH);
                        std::vector<uint8_t>  t0_fp8(got_fp8.begin(), got_fp8.begin() + kH);
                        if (tok0_ref_h4.empty()) {
                            tok0_ref_h4 = t0_h4;
                            tok0_ref_fp8 = t0_fp8;
                        } else {
                            CHECK(t0_h4 == tok0_ref_h4 && t0_fp8 == tok0_ref_fp8,
                                  "17D-A LPT BINV=1 token-0 mismatch at M=%d", M);
                        }
                    }
                } else {
                    std::vector<uint32_t> got_f32(num_elems);
                    CHECK_CUDA(cudaMemcpy(got_f32.data(), fx[r].d_moe_out, num_elems * 4u, cudaMemcpyDeviceToHost));
                    CHECK(got_f32 == ref_f32, "17D-A LPT f32 mismatch M=%d r=%d rsag=%d", M, r, use_rsag ? 1 : 0);
                }
            }
        }
    }
    std::printf("  [PASS] Part 17D-A LPT-1K 1-Wave Direct-MR: 0 bit diffs across all M & 4 ranks + BINV=1 exact!\n");
}

// ============================================================================
// TEST 2: Part 17D-A `wo_b` (Z2B `try_launch_wo_b` + `launch_wo_b_p12`) 0-ULP
// ============================================================================
void test_part17d_a_wob_1wave(LiveRing4Cluster& cl) {
    std::printf("[TEST 2] Part 17D-A: 1-Wave Direct-MR wo_b (Z2B + p12 | M=4,6,7,8,12,16,24,32)\n");
    constexpr int kMaxM = 32;
    std::array<uint8_t*, 4> d_mid_fp8{}, d_mid_sc{}, d_w_fp8{}, d_w_sc{};
    std::array<float*, 4>   d_ref_local{}, d_dmr_out{};
    std::array<ds41::z2b::RuntimeBridge, 4> bridges;

    for (int r = 0; r < 4; ++r) {
        std::vector<uint8_t> h_a(static_cast<size_t>(kMaxM) * kWobK);
        std::vector<uint8_t> h_as(static_cast<size_t>(kMaxM) * (kWobK / 32));
        std::vector<uint8_t> h_w(static_cast<size_t>(kH) * kWobK);
        std::vector<uint8_t> h_ws(static_cast<size_t>(kH) * (kWobK / 32));
        fill_random_mxfp8(h_a, h_as, 31000u + static_cast<uint32_t>(r));
        fill_random_mxfp8(h_w, h_ws, 32000u + static_cast<uint32_t>(r));
        // Realistic Gaussian-like exponent distribution for Z2B compression
        std::mt19937 grng(33000u + static_cast<uint32_t>(r));
        for (auto& b : h_w) {
            uint32_t p = grng() % 100u;
            uint8_t sgn = static_cast<uint8_t>((grng() & 1u) << 7);
            uint8_t exp = (p < 55u) ? 5u : ((p < 85u) ? 6u : ((p < 97u) ? 4u : 7u));
            uint8_t man = static_cast<uint8_t>(grng() & 7u);
            b = static_cast<uint8_t>(sgn | (exp << 3) | man);
        }
        CHECK_CUDA(cudaMalloc(&d_mid_fp8[r], h_a.size()));
        CHECK_CUDA(cudaMalloc(&d_mid_sc[r], h_as.size()));
        CHECK_CUDA(cudaMalloc(&d_w_fp8[r], h_w.size()));
        CHECK_CUDA(cudaMalloc(&d_w_sc[r], h_ws.size()));
        CHECK_CUDA(cudaMalloc(&d_ref_local[r], static_cast<size_t>(kMaxM) * kH * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_dmr_out[r], static_cast<size_t>(kMaxM) * kH * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_mid_fp8[r], h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_mid_sc[r], h_as.data(), h_as.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_w_fp8[r], h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_w_sc[r], h_ws.data(), h_ws.size(), cudaMemcpyHostToDevice));

        ds41::z2b::RuntimeBridge::InitSource src{};
        src.layer_id = 0; src.kind = ds41::z2b::Z2bMatrixKind::WoB;
        src.d_weight = d_w_fp8[r]; src.d_scale = d_w_sc[r];
        src.N = kH; src.K = kWobK; src.src_cols = kWobK; src.col_off = 0u;
        ds41::z2b::Z2bRuntimeConfig zcfg{};
        zcfg.enabled = true; zcfg.min_free_ram_mib = 0u; zcfg.headroom_mib = 0u; zcfg.max_size_ratio = 0.0;
        CHECK(bridges[r].init_from_sources({src}, 1, r, cl.streams[r], zcfg), "Z2B init failed r=%d", r);
    }

    for (int M : {4, 6, 7, 8, 12, 16, 24, 32}) {
        const size_t num_elems = static_cast<size_t>(M) * kH;
        const uint32_t flags = kRingFlagRsbalDualRail | kRingFlagInlineHint;
        for (int kernel_kind = 0; kernel_kind < 2; ++kernel_kind) { // 0=Z2B, 1=p12
            // Reference local matmul -> host canonical sum -> RNE BF16 -> FP32
            for (int r = 0; r < 4; ++r) {
                if (kernel_kind == 0) {
                    CHECK(bridges[r].try_launch_wo_b(0, d_mid_fp8[r], d_mid_sc[r], d_ref_local[r],
                                                     M, kH, kWobK, 0, (M <= 16), cl.streams[r]),
                          "Z2B ref failed M=%d", M);
                } else {
                    ds41::decode_fused::launch_wo_b_p12(
                        d_mid_fp8[r], d_mid_sc[r], d_w_fp8[r], d_w_sc[r], d_ref_local[r],
                        M, kH, kWobK, 0, kWobK, cl.streams[r]);
                }
            }
            cl.sync_all_streams();
            std::array<std::vector<float>, 4> h_loc;
            for (int r = 0; r < 4; ++r) {
                h_loc[r].resize(num_elems);
                CHECK_CUDA(cudaMemcpy(h_loc[r].data(), d_ref_local[r], num_elems * 4u, cudaMemcpyDeviceToHost));
            }
            std::vector<uint32_t> ref_f32_bits(num_elems);
            for (size_t i = 0; i < num_elems; ++i) {
                const float s = (h_loc[0][i] + h_loc[1][i]) + (h_loc[2][i] + h_loc[3][i]);
                ref_f32_bits[i] = f32_bits(bf16_to_float_host(float_to_bf16_rn_host(s)));
            }

            // Direct-MR 1-Wave RS_F32_AG_BF16_2ROUND!
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = cl.allocs[r].control_dev();
                auto* ds   = cl.allocs[r].dev_state();
                CHECK_CUDA(cudaMemsetAsync(d_dmr_out[r], 0, num_elems * 4u, cl.streams[r]));
                WormholeEpilogueSink sink{};
                sink.ring_ctrl       = ctrl;
                sink.ring_ds         = ds;
                sink.wave_sync       = cl.d_wave_sync[r];
                sink.tx_layout       = WormholeTxLayout::ROW_MAJOR;
                sink.direct_mr_op    = GpuDirectRingOp::RS_F32_AG_BF16_2ROUND;
                sink.direct_mr_flags = flags;
                sink.direct_mr_1wave = true;
                if (kernel_kind == 0) {
                    CHECK(bridges[r].try_launch_wo_b(0, d_mid_fp8[r], d_mid_sc[r], d_dmr_out[r],
                                                     M, kH, kWobK, 0, (M <= 16), cl.streams[r], sink),
                          "Z2B Direct-MR failed M=%d", M);
                } else {
                    ds41::decode_fused::launch_wo_b_p12(
                        d_mid_fp8[r], d_mid_sc[r], d_w_fp8[r], d_w_sc[r], d_dmr_out[r],
                        M, kH, kWobK, 0, kWobK, cl.streams[r], -1, sink);
                }
            }
            for (int r = 0; r < 4; ++r) CHECK_CUDA(cudaStreamSynchronize(cl.streams[r]));
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = cl.allocs[r].control_dev();
                auto* ds   = cl.allocs[r].dev_state();
                ds41_ring_wait_bf16ag_1thread_kernel<<<1, 32, 0, cl.streams[r]>>>(ctrl, num_elems, 40000000u, 0ull, ds);
                ds41_ring_unpack_bf16ag_vec_kernel<<<32, 256, 0, cl.streams[r]>>>(
                    ctrl, d_dmr_out[r], nullptr, num_elems, 0ull, ds);
            }
            cl.sync_all_streams("T2_wob");

            for (int r = 0; r < 4; ++r) {
                std::vector<uint32_t> got(num_elems);
                CHECK_CUDA(cudaMemcpy(got.data(), d_dmr_out[r], num_elems * 4u, cudaMemcpyDeviceToHost));
                CHECK(got == ref_f32_bits, "17D-A wo_b mismatch kind=%d M=%d r=%d", kernel_kind, M, r);
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        cudaFree(d_mid_fp8[r]); cudaFree(d_mid_sc[r]);
        cudaFree(d_w_fp8[r]);   cudaFree(d_w_sc[r]);
        cudaFree(d_ref_local[r]); cudaFree(d_dmr_out[r]);
    }
    std::printf("  [PASS] Part 17D-A wo_b 1-Wave Direct-MR (Z2B & p12): 0 bit diffs across M=4..32 & all 4 ranks!\n");
}

// ============================================================================
// TEST 3: Part 17D-B — Wave-Major LPT-1K + 2-Wave Wormhole (`2560+2560` M=9..32
//   AND Asymmetric `4096+1024` M=6..8) 0-ULP Parity + Early Wave-0 Fire!
// ============================================================================
void test_part17d_b_lpt_2wave_wormhole(LiveRing4Cluster& cl, std::array<MoeRankFixture, 4>& fx, bool split) {
    std::printf("[TEST 3] Part 17D-B: Wave-Major LPT-1K + 2-Wave Wormhole (4096+1024 M=6..8 & 2560+2560 M=9..32)\n");
    std::vector<uint16_t> tok0_ref_h4;
    std::vector<uint8_t>  tok0_ref_fp8;

    const std::vector<std::pair<int, uint32_t>> cases = {
        {6, 4096u}, {7, 4096u}, {8, 4096u},
        {9, 2560u}, {12, 2560u}, {16, 2560u}, {24, 2560u}, {32, 2560u}
    };
    for (auto [M, w0_cols] : cases) {
        const CsrRouting csr = build_zipf_routing(M, MoeRankFixture::kE, 1701u);
        const size_t num_elems = static_cast<size_t>(M) * kH;
        const uint32_t flags = kRingFlagRsbalDualRail | kRingFlagInlineHint;

        // A. Baseline: Standard LPT-1K -> stage+signal RS_F32_AG_BF16_2ROUND -> fused mHC / unpack
        for (int r = 0; r < 4; ++r) {
            fx[r].upload_routing(csr, cl.streams[r]);
            launch_decode_moe_lpt_fused(
                fx[r].d_act_fp8, fx[r].d_act_sc,
                fx[r].d_expert_rows, fx[r].d_pair_rw, fx[r].d_pair_slot,
                fx[r].d_expert_offs, fx[r].d_active_exp, fx[r].d_num_active,
                fx[r].d_w1_ptrs, fx[r].d_s1_ptrs, fx[r].d_s1_offs,
                fx[r].d_w3_ptrs, fx[r].d_s3_ptrs, fx[r].d_s3_offs,
                fx[r].d_w2_ptrs, fx[r].d_s2_ptrs, fx[r].d_s2_offs,
                fx[r].d_moe_act_fp8, fx[r].d_moe_act_sc,
                fx[r].d_shared_out, fx[r].d_pair_out, fx[r].d_moe_out_ref,
                fx[r].d_ticket, fx[r].d_lpt_state, M, kH, kI, kSMs, cl.streams[r]);

            auto* ctrl = cl.allocs[r].control_dev();
            auto* ds   = cl.allocs[r].dev_state();
            ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, cl.streams[r]>>>(ctrl, ds);
            ds41_ring_stage_tx_f32_kernel<<<32, 256, 0, cl.streams[r]>>>(ctrl, fx[r].d_moe_out_ref, num_elems, ds);
            ds41_ring_signal_ready_kernel<<<1, 1, 0, cl.streams[r]>>>(
                ctrl, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, num_elems, 4u, flags, ds);
        }
        for (int r = 0; r < 4; ++r) CHECK_CUDA(cudaStreamSynchronize(cl.streams[r]));
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = cl.allocs[r].control_dev();
            auto* ds   = cl.allocs[r].dev_state();
            ds41_ring_wait_bf16ag_1thread_kernel<<<1, 32, 0, cl.streams[r]>>>(ctrl, num_elems, 40000000u, 0ull, ds);
            if (M <= ds41::pdl_epilogue::kPdlMaxM) {
                CHECK_CUDA(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                    true, ctrl, ds, 0ull,
                    fx[r].d_h4_in, fx[r].d_hc_post, fx[r].d_hc_comb, fx[r].d_next_pre_mix, fx[r].d_next_norm_w,
                    fx[r].d_h4_out, fx[r].d_out_rsqrt, fx[r].d_x_out, fx[r].d_ep_fp8, fx[r].d_ep_sc,
                    fx[r].d_pdl_scratch, M, kH, kRmsNormEps, cl.streams[r]));
            } else {
                ds41_ring_unpack_bf16ag_vec_kernel<<<32, 256, 0, cl.streams[r]>>>(
                    ctrl, fx[r].d_moe_out_ref, nullptr, num_elems, 0ull, ds);
            }
        }
        cl.sync_all_streams("T3_A_base");

        std::vector<uint16_t> ref_h4(static_cast<size_t>(M) * 4u * kH);
        std::vector<uint8_t>  ref_fp8(num_elems), ref_sc(num_elems / 32u);
        std::vector<uint32_t> ref_f32(num_elems);
        if (M <= ds41::pdl_epilogue::kPdlMaxM) {
            CHECK_CUDA(cudaMemcpy(ref_h4.data(), fx[0].d_h4_out, ref_h4.size() * 2u, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ref_fp8.data(), fx[0].d_ep_fp8, ref_fp8.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ref_sc.data(), fx[0].d_ep_sc, ref_sc.size(), cudaMemcpyDeviceToHost));
        } else {
            CHECK_CUDA(cudaMemcpy(ref_f32.data(), fx[0].d_moe_out_ref, num_elems * 4u, cudaMemcpyDeviceToHost));
        }

        // B. Pass 17D-B: Wave-Major LPT-1K + 2-Wave Wormhole!
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = cl.allocs[r].control_dev();
            auto* ds   = cl.allocs[r].dev_state();
            CHECK_CUDA(cudaMemsetAsync(fx[r].d_h4_out, 0, ref_h4.size() * 2u, cl.streams[r]));
            CHECK_CUDA(cudaMemsetAsync(fx[r].d_ep_fp8, 0, ref_fp8.size(), cl.streams[r]));
            CHECK_CUDA(cudaMemsetAsync(fx[r].d_moe_out, 0, num_elems * 4u, cl.streams[r]));

            LptDirectMrSink sink{};
            sink.mode      = LptDirectMrMode::WORMHOLE_2WAVE;
            sink.ring_ctrl = ctrl;
            sink.ring_ds   = ds;
            sink.wave_sync = cl.d_wave_sync[r];
            sink.flags     = flags;
            sink.M         = M;
            sink.w0_cols   = static_cast<int>(w0_cols);

            launch_decode_moe_lpt_ordered(split, [] { return true; },
                fx[r].d_act_fp8, fx[r].d_act_sc,
                fx[r].d_expert_rows, fx[r].d_pair_rw, fx[r].d_pair_slot,
                fx[r].d_expert_offs, fx[r].d_active_exp, fx[r].d_num_active,
                fx[r].d_w1_ptrs, fx[r].d_s1_ptrs, fx[r].d_s1_offs,
                fx[r].d_w3_ptrs, fx[r].d_s3_ptrs, fx[r].d_s3_offs,
                fx[r].d_w2_ptrs, fx[r].d_s2_ptrs, fx[r].d_s2_offs,
                fx[r].d_moe_act_fp8, fx[r].d_moe_act_sc,
                fx[r].d_shared_out, fx[r].d_pair_out, fx[r].d_moe_out,
                fx[r].d_ticket, fx[r].d_lpt_state, M, kH, kI, kSMs, cl.streams[r], -1, nullptr, -1, sink);
        }
        for (int r = 0; r < 4; ++r) CHECK_CUDA(cudaStreamSynchronize(cl.streams[r]));
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = cl.allocs[r].control_dev();
            auto* ds   = cl.allocs[r].dev_state();
            if (M <= ds41::pdl_epilogue::kPdlMaxM) {
                ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
                    dim3(1u), dim3(32u), 0u, cl.streams[r],
                    ds41_ring_wormhole_2wave_wait_1warp_kernel<true>,
                    ctrl, ds, 0ull, 40000000u,
                    static_cast<const void*>(nullptr), size_t(0),
                    static_cast<const void*>(nullptr), size_t(0),
                    static_cast<ds41::l2pf_windows::PostCursor*>(nullptr));
                CHECK_CUDA(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                    true, ctrl, ds, 0ull,
                    fx[r].d_h4_in, fx[r].d_hc_post, fx[r].d_hc_comb, fx[r].d_next_pre_mix, fx[r].d_next_norm_w,
                    fx[r].d_h4_out, fx[r].d_out_rsqrt, fx[r].d_x_out, fx[r].d_ep_fp8, fx[r].d_ep_sc,
                    fx[r].d_pdl_scratch, M, kH, kRmsNormEps, cl.streams[r], false, /*wormhole_2wave=*/true));
            } else {
                launch_ring_wormhole_2wave_wait_and_unpack(
                    ctrl, ds, nullptr, fx[r].d_moe_out, M, cl.streams[r], 0ull, false);
            }
        }
        cl.sync_all_streams("T3_B_2wave");

        for (int r = 0; r < 4; ++r) {
            if (M <= ds41::pdl_epilogue::kPdlMaxM) {
                std::vector<uint16_t> got_h4(ref_h4.size());
                std::vector<uint8_t>  got_fp8(ref_fp8.size()), got_sc(ref_sc.size());
                CHECK_CUDA(cudaMemcpy(got_h4.data(), fx[r].d_h4_out, got_h4.size() * 2u, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_fp8.data(), fx[r].d_ep_fp8, got_fp8.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_sc.data(), fx[r].d_ep_sc, got_sc.size(), cudaMemcpyDeviceToHost));
                CHECK(got_h4 == ref_h4, "17D-B 2-Wave h4 mismatch M=%d w0=%u r=%d", M, w0_cols, r);
                CHECK(got_fp8 == ref_fp8, "17D-B 2-Wave fp8 mismatch M=%d w0=%u r=%d", M, w0_cols, r);
                CHECK(got_sc == ref_sc, "17D-B 2-Wave sc mismatch M=%d w0=%u r=%d", M, w0_cols, r);
                if (r == 0) {
                    std::vector<uint16_t> t0_h4(got_h4.begin(), got_h4.begin() + 4 * kH);
                    std::vector<uint8_t>  t0_fp8(got_fp8.begin(), got_fp8.begin() + kH);
                    if (tok0_ref_h4.empty()) {
                        tok0_ref_h4 = t0_h4; tok0_ref_fp8 = t0_fp8;
                    } else {
                        CHECK(t0_h4 == tok0_ref_h4 && t0_fp8 == tok0_ref_fp8,
                              "17D-B 2-Wave BINV=1 token-0 mismatch M=%d w0=%u", M, w0_cols);
                    }
                }
            } else {
                std::vector<uint32_t> got_f32(num_elems);
                CHECK_CUDA(cudaMemcpy(got_f32.data(), fx[r].d_moe_out, num_elems * 4u, cudaMemcpyDeviceToHost));
                CHECK(got_f32 == ref_f32, "17D-B 2-Wave f32 mismatch M=%d w0=%u r=%d", M, w0_cols, r);
            }
        }
    }

    // Verify Wave-0 doorbell fires STRICTLY BEFORE Wave-1 finishes at M=16 (2560+2560)!
    // Watch on a host CPU thread so 144-CTA LPT-1K cannot delay a GPU watcher CTA!
    {
        const int M = 16;
        const CsrRouting csr = build_zipf_routing(M, MoeRankFixture::kE, 1702u);
        for (int r = 0; r < 4; ++r) fx[r].upload_routing(csr, cl.streams[r]);
        cl.sync_all_streams();

        auto* c0 = cl.allocs[0].control_host();
        const uint64_t target_seq = ring_host_load_acquire(&c0->gpu_seq_counter) + 1ull;
        const uint32_t sidx = ring_slot_index(target_seq, c0->initial_seq);
        auto& slot0 = c0->slots[sidx];
        std::atomic<int64_t> t_w0_ns{0}, t_w1_ns{0};
        std::atomic<bool> watcher_ready{false};
        std::thread watcher([&]() {
            watcher_ready.store(true, std::memory_order_release);
            const auto t_base = std::chrono::steady_clock::now();
            while (t_w0_ns.load(std::memory_order_relaxed) == 0 || t_w1_ns.load(std::memory_order_relaxed) == 0) {
                if (t_w0_ns.load(std::memory_order_relaxed) == 0 &&
                    ring_host_load_acquire(&slot0.gpu_wave_ready_seq[0].seq) >= target_seq) {
                    t_w0_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t_base).count() + 1, std::memory_order_relaxed);
                }
                if (t_w1_ns.load(std::memory_order_relaxed) == 0 &&
                    ring_host_load_acquire(&slot0.gpu_wave_ready_seq[1].seq) >= target_seq) {
                    t_w1_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t_base).count() + 1, std::memory_order_relaxed);
                }
                ring_cpu_pause();
            }
        });
        while (!watcher_ready.load(std::memory_order_acquire)) ring_cpu_pause();

        for (int r = 0; r < 4; ++r) {
            auto* ctrl = cl.allocs[r].control_dev();
            auto* ds   = cl.allocs[r].dev_state();
            LptDirectMrSink sink{};
            sink.mode = LptDirectMrMode::WORMHOLE_2WAVE;
            sink.ring_ctrl = ctrl; sink.ring_ds = ds; sink.wave_sync = cl.d_wave_sync[r];
            sink.flags = kRingFlagRsbalDualRail | kRingFlagInlineHint;
            sink.M = M;
            sink.w0_cols = 2560;
            launch_decode_moe_lpt_ordered(split, [] { return true; },
                fx[r].d_act_fp8, fx[r].d_act_sc,
                fx[r].d_expert_rows, fx[r].d_pair_rw, fx[r].d_pair_slot,
                fx[r].d_expert_offs, fx[r].d_active_exp, fx[r].d_num_active,
                fx[r].d_w1_ptrs, fx[r].d_s1_ptrs, fx[r].d_s1_offs,
                fx[r].d_w3_ptrs, fx[r].d_s3_ptrs, fx[r].d_s3_offs,
                fx[r].d_w2_ptrs, fx[r].d_s2_ptrs, fx[r].d_s2_offs,
                fx[r].d_moe_act_fp8, fx[r].d_moe_act_sc,
                fx[r].d_shared_out, fx[r].d_pair_out, fx[r].d_moe_out,
                fx[r].d_ticket, fx[r].d_lpt_state, M, kH, kI, kSMs, cl.streams[r], -1, nullptr, -1, sink);
        }
        for (int r = 0; r < 4; ++r) CHECK_CUDA(cudaStreamSynchronize(cl.streams[r]));
        for (int r = 0; r < 4; ++r) {
            launch_ring_wormhole_2wave_wait_and_unpack(
                cl.allocs[r].control_dev(), cl.allocs[r].dev_state(),
                nullptr, fx[r].d_moe_out, M, cl.streams[r], 0ull, false);
        }
        cl.sync_all_streams("T3_early_fire");
        watcher.join();
        const int64_t tw0 = t_w0_ns.load();
        const int64_t tw1 = t_w1_ns.load();
        const double lead_us = static_cast<double>(tw1 - tw0) / 1000.0;
        CHECK(tw0 > 0 && tw1 > tw0, "Wave-0 must fire strictly before Wave-1 (tw0=%lld tw1=%lld)!",
              static_cast<long long>(tw0), static_cast<long long>(tw1));
        std::printf("  [PASS] Part 17D-B Wave-Major 2-Wave Wormhole: 0 bit diffs (4096+1024 & 2560+2560) + BINV=1 + Wave-0 early-fire lead = %.1f us!\n",
                    lead_us);
    }
}

// ============================================================================
// TEST 4: Part 17D-C — Direct-MR QKV AG (`M = 4,6,7,8,12,16,24,32`) 0-ULP!
// ============================================================================
void test_part17d_c_qkv_direct_mr(LiveRing4Cluster& cl) {
    std::printf("[TEST 4] Part 17D-C: Direct-MR QKV AG (wq_a+wkv -> tx_buf -> 1-warp wait -> qkv_post_norms | M=4..32)\n");
    constexpr int kMaxM = 32;
    uint8_t *d_a = nullptr, *d_as = nullptr, *d_wq = nullptr, *d_wqs = nullptr, *d_wkv = nullptr, *d_wkvs = nullptr;
    __nv_bfloat16 *d_qn = nullptr, *d_kvn = nullptr;
    int32_t* d_pos = nullptr;
    float* d_freqs = nullptr;

    std::vector<uint8_t> h_a(static_cast<size_t>(kMaxM) * kH), h_as(static_cast<size_t>(kMaxM) * (kH / 32));
    std::vector<uint8_t> h_wq(static_cast<size_t>(kQLoraRank) * kH), h_wqs(static_cast<size_t>(kQLoraRank) * (kH / 32));
    std::vector<uint8_t> h_wkv(static_cast<size_t>(kHeadDim) * kH), h_wkvs(static_cast<size_t>(kHeadDim) * (kH / 32));
    fill_random_mxfp8(h_a, h_as, 41001u);
    fill_random_mxfp8(h_wq, h_wqs, 41002u);
    fill_random_mxfp8(h_wkv, h_wkvs, 41003u);

    CHECK_CUDA(cudaMalloc(&d_a, h_a.size())); CHECK_CUDA(cudaMalloc(&d_as, h_as.size()));
    CHECK_CUDA(cudaMalloc(&d_wq, h_wq.size())); CHECK_CUDA(cudaMalloc(&d_wqs, h_wqs.size()));
    CHECK_CUDA(cudaMalloc(&d_wkv, h_wkv.size())); CHECK_CUDA(cudaMalloc(&d_wkvs, h_wkvs.size()));
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_as, h_as.data(), h_as.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wq, h_wq.data(), h_wq.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wqs, h_wqs.data(), h_wqs.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wkv, h_wkv.data(), h_wkv.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wkvs, h_wkvs.data(), h_wkvs.size(), cudaMemcpyHostToDevice));

    std::mt19937 rng(42000u);
    std::uniform_real_distribution<float> dist(0.8f, 1.2f);
    std::vector<uint16_t> h_qn(kQLoraRank), h_kvn(kHeadDim);
    for (auto& v : h_qn) v = float_to_bf16_rn_host(dist(rng));
    for (auto& v : h_kvn) v = float_to_bf16_rn_host(dist(rng));
    std::vector<int32_t> h_pos(kMaxM);
    for (int i = 0; i < kMaxM; ++i) h_pos[static_cast<size_t>(i)] = 100 + i;
    std::vector<float> h_freqs(32);
    for (int i = 0; i < 32; ++i) h_freqs[static_cast<size_t>(i)] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / 64.0f);

    CHECK_CUDA(cudaMalloc(&d_qn, h_qn.size() * 2u)); CHECK_CUDA(cudaMalloc(&d_kvn, h_kvn.size() * 2u));
    CHECK_CUDA(cudaMalloc(&d_pos, h_pos.size() * 4u)); CHECK_CUDA(cudaMalloc(&d_freqs, h_freqs.size() * 4u));
    CHECK_CUDA(cudaMemcpy(d_qn, h_qn.data(), h_qn.size() * 2u, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kvn, h_kvn.data(), h_kvn.size() * 2u, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 4u, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_freqs, h_freqs.data(), h_freqs.size() * 4u, cudaMemcpyHostToDevice));

    std::array<__nv_bfloat16*, 4> d_tx{}, d_ag{}, d_qr{}, d_kv{};
    std::array<uint8_t*, 4> d_qfp8{}, d_qsc{};
    for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaMalloc(&d_tx[r], static_cast<size_t>(kMaxM) * (kQrLoc + kKvLoc) * 2u));
        CHECK_CUDA(cudaMalloc(&d_ag[r], static_cast<size_t>(4 * kMaxM) * (kQrLoc + kKvLoc) * 2u));
        CHECK_CUDA(cudaMalloc(&d_qr[r], static_cast<size_t>(kMaxM) * kQLoraRank * 2u));
        CHECK_CUDA(cudaMalloc(&d_kv[r], static_cast<size_t>(kMaxM) * kHeadDim * 2u));
        CHECK_CUDA(cudaMalloc(&d_qfp8[r], static_cast<size_t>(kMaxM) * kQLoraRank));
        CHECK_CUDA(cudaMalloc(&d_qsc[r], static_cast<size_t>(kMaxM) * (kQLoraRank / 32)));
    }

    for (int M : {4, 6, 7, 8, 12, 16, 24, 32}) {
        const size_t elems_per_rank = static_cast<size_t>(M) * static_cast<size_t>(kQrLoc + kKvLoc);
        const uint32_t flags = kRingFlagRsbalDualRail | kRingFlagInlineHint;

        // A. Baseline: launch_fused_qkv_shard -> stage_and_signal_bf16 -> wait_and_unpack -> post_norms(ag_buf)
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = cl.allocs[r].control_dev();
            auto* ds   = cl.allocs[r].dev_state();
            ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
                d_a, d_as, d_wq, d_wqs, d_wkv, d_wkvs, d_tx[r],
                M, kQrLoc, kKvLoc, kH, r * kQrLoc, r * kKvLoc, cl.streams[r]);
            ds41_ring_stage_and_signal_bf16_kernel<<<1, 512, 0, cl.streams[r]>>>(
                ctrl, d_tx[r], GpuDirectRingOp::ALLGATHER_BF16_1HOP, elems_per_rank, flags, ds);
        }
        for (int r = 0; r < 4; ++r) CHECK_CUDA(cudaStreamSynchronize(cl.streams[r]));
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = cl.allocs[r].control_dev();
            auto* ds   = cl.allocs[r].dev_state();
            ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernel<<<1, 512, 0, cl.streams[r]>>>(
                ctrl, d_ag[r], elems_per_rank, elems_per_rank, 1ull, 0ull, 40000000u, 0ull, ds);
            ds41::decode_fused::launch_fused_qkv_post_norms_p12(
                d_ag[r], d_qr[r], d_kv[r], d_qn, ds41::pack::DTYPE_BF16, d_kvn, ds41::pack::DTYPE_BF16,
                d_pos, d_freqs, d_qfp8[r], d_qsc[r], M, kRmsNormEps, cl.streams[r]);
        }
        cl.sync_all_streams("T4_A_qkv_base");

        std::vector<uint16_t> ref_qr(static_cast<size_t>(M) * kQLoraRank), ref_kv(static_cast<size_t>(M) * kHeadDim);
        std::vector<uint8_t>  ref_fp8(static_cast<size_t>(M) * kQLoraRank), ref_sc(static_cast<size_t>(M) * (kQLoraRank / 32));
        CHECK_CUDA(cudaMemcpy(ref_qr.data(), d_qr[0], ref_qr.size() * 2u, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref_kv.data(), d_kv[0], ref_kv.size() * 2u, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref_fp8.data(), d_qfp8[0], ref_fp8.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ref_sc.data(), d_qsc[0], ref_sc.size(), cudaMemcpyDeviceToHost));

        // B. Pass 17D-C: Direct-MR QKV AG -> 1-warp wait -> post_norms direct from ring slot!
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = cl.allocs[r].control_dev();
            auto* ds   = cl.allocs[r].dev_state();
            CHECK_CUDA(cudaMemsetAsync(d_qr[r], 0, ref_qr.size() * 2u, cl.streams[r]));
            CHECK_CUDA(cudaMemsetAsync(d_kv[r], 0, ref_kv.size() * 2u, cl.streams[r]));
            CHECK_CUDA(cudaMemsetAsync(d_qfp8[r], 0, ref_fp8.size(), cl.streams[r]));
            CHECK_CUDA(cudaMemsetAsync(d_qsc[r], 0, ref_sc.size(), cl.streams[r]));

            ds41::decode_fused::QkvDirectMrSink qkv_sink{ctrl, ds, cl.d_wave_sync[r], flags};
            ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
                d_a, d_as, d_wq, d_wqs, d_wkv, d_wkvs, d_tx[r],
                M, kQrLoc, kKvLoc, kH, r * kQrLoc, r * kKvLoc, cl.streams[r], -1, qkv_sink);
        }
        for (int r = 0; r < 4; ++r) CHECK_CUDA(cudaStreamSynchronize(cl.streams[r]));
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = cl.allocs[r].control_dev();
            auto* ds   = cl.allocs[r].dev_state();
            ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, cl.streams[r]>>>(
                ctrl, elems_per_rank * sizeof(uint16_t), 40000000u, 0ull, ds);
            ds41::decode_fused::launch_fused_qkv_post_norms_p12(
                nullptr, d_qr[r], d_kv[r], d_qn, ds41::pack::DTYPE_BF16, d_kvn, ds41::pack::DTYPE_BF16,
                d_pos, d_freqs, d_qfp8[r], d_qsc[r], M, kRmsNormEps, cl.streams[r], -1, ctrl, ds);
        }
        cl.sync_all_streams("T4_B_qkv_dmr");

        for (int r = 0; r < 4; ++r) {
            std::vector<uint16_t> got_qr(ref_qr.size()), got_kv(ref_kv.size());
            std::vector<uint8_t>  got_fp8(ref_fp8.size()), got_sc(ref_sc.size());
            CHECK_CUDA(cudaMemcpy(got_qr.data(), d_qr[r], got_qr.size() * 2u, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_kv.data(), d_kv[r], got_kv.size() * 2u, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_fp8.data(), d_qfp8[r], got_fp8.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_sc.data(), d_qsc[r], got_sc.size(), cudaMemcpyDeviceToHost));
            CHECK(got_qr == ref_qr, "17D-C QKV qr mismatch M=%d r=%d", M, r);
            CHECK(got_kv == ref_kv, "17D-C QKV kv mismatch M=%d r=%d", M, r);
            CHECK(got_fp8 == ref_fp8, "17D-C QKV fp8 mismatch M=%d r=%d", M, r);
            CHECK(got_sc == ref_sc, "17D-C QKV sc mismatch M=%d r=%d", M, r);
        }
    }

    cudaFree(d_a); cudaFree(d_as); cudaFree(d_wq); cudaFree(d_wqs); cudaFree(d_wkv); cudaFree(d_wkvs);
    cudaFree(d_qn); cudaFree(d_kvn); cudaFree(d_pos); cudaFree(d_freqs);
    for (int r = 0; r < 4; ++r) {
        cudaFree(d_tx[r]); cudaFree(d_ag[r]); cudaFree(d_qr[r]);
        cudaFree(d_kv[r]); cudaFree(d_qfp8[r]); cudaFree(d_qsc[r]);
    }
    std::printf("  [PASS] Part 17D-C Direct-MR QKV AG: 0 bit diffs across M=4..32 & all 4 ranks!\n");
}

// ============================================================================
// PeerMirrorDriver: 3 live peer host threads mirroring Rank 0's doorbells &
//   wave doorbells on real CU_MEM_HOST_NUMA slabs so Rank 0 runs a TRUE
//   unsplit GPU CUDA Graph at 100% GB10 SM & LPDDR5X capacity!
// ============================================================================
class PeerMirrorDriver {
public:
    explicit PeerMirrorDriver(LiveRing4Cluster& cl) : cl_(cl) {
        // Seed constant non-zero payloads in peer tx_bufs across all 3 rotating slots
        for (int r = 1; r < 4; ++r) {
            auto* ctrl = cl_.allocs[r].control_host();
            for (uint32_t s = 0; s < kGpuDirectRingSlots; ++s) {
                float* p = reinterpret_cast<float*>(ctrl->slots[s].tx_buf);
                const size_t n = std::min<size_t>(ctrl->slots[s].tx_capacity_bytes / sizeof(float), 32u * 5120u);
                for (size_t i = 0; i < n; ++i) {
                    p[i] = 0.01f * static_cast<float>((r * 7 + static_cast<int>(i % 13)) - 10);
                }
            }
        }
        const uint64_t start_seq = ring_host_load_acquire(&cl_.allocs[0].control_host()->gpu_seq_counter);
        for (int r = 1; r < 4; ++r) {
            threads_[r - 1] = std::thread([this, r, start_seq]() { run_peer(r, start_seq); });
        }
    }

    ~PeerMirrorDriver() { stop(); }

    void stop() {
        if (!stopped_.exchange(true, std::memory_order_acq_rel)) {
            for (auto& t : threads_) {
                if (t.joinable()) t.join();
            }
            // Sync peer device state seq counters in case later 4-GPU tests run!
            for (int r = 1; r < 4; ++r) {
                (void)cl_.allocs[r].sync_dev_state();
            }
        }
    }

private:
    void run_peer(int r, uint64_t start_seq) {
        auto* c0 = cl_.allocs[0].control_host();
        auto* cr = cl_.allocs[r].control_host();
        uint64_t seq = start_seq + 1ull;
        while (!stopped_.load(std::memory_order_acquire)) {
            const uint32_t sidx = ring_slot_index(seq, c0->initial_seq);
            auto& s0 = c0->slots[sidx];
            if (!ring_seq_reached(ring_host_load_acquire(&s0.gpu_ready_seq), seq)) {
                ring_cpu_pause();
                continue;
            }
            auto& sr = cr->slots[sidx];
            while (seq > cr->initial_seq + kGpuDirectRingSlots) {
                if (stopped_.load(std::memory_order_acquire)) return;
                if (ring_host_load_acquire(&sr.send_done_seq) + kGpuDirectRingSlots >= seq) break;
                ring_cpu_pause();
            }
            const GpuDirectRingOp op = s0.op;
            sr.op          = op;
            sr.flags       = s0.flags;
            sr.elem_count  = s0.elem_count;
            sr.dtype_bytes = s0.dtype_bytes;
            sr.reserved0   = s0.reserved0;
            ring_host_to_gpu_dma_fence();
            ring_host_store_release(&sr.gpu_ready_seq, seq);
            ring_host_store_release(&cr->gpu_seq_counter, seq);

            if (op == GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16) {
                for (uint32_t w = 0u; w < kRingWormhole2WaveNumWaves; ++w) {
                    while (!ring_seq_reached(ring_host_load_acquire(&s0.gpu_wave_ready_seq[w].seq), seq)) {
                        if (stopped_.load(std::memory_order_acquire)) return;
                        ring_cpu_pause();
                    }
                    ring_host_store_release(&sr.gpu_wave_ready_seq[w].seq, seq);
                }
            } else if (op == GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16 ||
                       op == GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR) {
                for (uint32_t w = 0u; w < kRingWormholeNumWaves; ++w) {
                    while (!ring_seq_reached(ring_host_load_acquire(&s0.gpu_wave_ready_seq[w].seq), seq)) {
                        if (stopped_.load(std::memory_order_acquire)) return;
                        ring_cpu_pause();
                    }
                    ring_host_store_release(&sr.gpu_wave_ready_seq[w].seq, seq);
                }
            }
            ++seq;
        }
    }

    LiveRing4Cluster& cl_;
    std::atomic<bool> stopped_{false};
    std::array<std::thread, 3> threads_;
};

// ============================================================================
// TEST 5: 200-Step Unsplit Rank-0 CUDA Graph Capture & Replay (66+ Ring Wraps!)
// ============================================================================
void test_200_step_cuda_graph_replay(LiveRing4Cluster& cl, std::array<MoeRankFixture, 4>& fx) {
    std::printf("[TEST 5] 200-Step Unsplit CUDA Graph Replay across rotating 3-slot rings (17D-A M=6 & 17D-B M=16)\n");
    PeerMirrorDriver peers(cl);
    for (int mode = 0; mode < 2; ++mode) { // 0: 17D-A 1-Wave M=6 | 1: 17D-B 2-Wave 2560+2560 M=16
        const int M = (mode == 0) ? 6 : 16;
        const size_t num_elems = static_cast<size_t>(M) * kH;
        const CsrRouting csr = build_zipf_routing(M, MoeRankFixture::kE, 1755u + static_cast<uint32_t>(mode));
        fx[0].upload_routing(csr, cl.streams[0]);
        CHECK_CUDA(cudaStreamSynchronize(cl.streams[0]));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        auto* ctrl = cl.allocs[0].control_dev();
        auto* ds   = cl.allocs[0].dev_state();
        CHECK_CUDA(cudaStreamBeginCapture(cl.streams[0], cudaStreamCaptureModeRelaxed));
        LptDirectMrSink sink{};
        sink.ring_ctrl = ctrl;
        sink.ring_ds   = ds;
        sink.flags     = kRingFlagRsbalDualRail | kRingFlagInlineHint;
        sink.M         = M;
        if (mode == 0) {
            sink.mode = LptDirectMrMode::DIRECT_MR_1WAVE;
            sink.op   = GpuDirectRingOp::RS_F32_AG_BF16_2ROUND;
        } else {
            sink.mode      = LptDirectMrMode::WORMHOLE_2WAVE;
            sink.wave_sync = cl.d_wave_sync[0];
            sink.w0_cols   = 2560;
        }
        launch_decode_moe_lpt_fused(
            fx[0].d_act_fp8, fx[0].d_act_sc,
            fx[0].d_expert_rows, fx[0].d_pair_rw, fx[0].d_pair_slot,
            fx[0].d_expert_offs, fx[0].d_active_exp, fx[0].d_num_active,
            fx[0].d_w1_ptrs, fx[0].d_s1_ptrs, fx[0].d_s1_offs,
            fx[0].d_w3_ptrs, fx[0].d_s3_ptrs, fx[0].d_s3_offs,
            fx[0].d_w2_ptrs, fx[0].d_s2_ptrs, fx[0].d_s2_offs,
            fx[0].d_moe_act_fp8, fx[0].d_moe_act_sc,
            fx[0].d_shared_out, fx[0].d_pair_out, fx[0].d_moe_out,
            fx[0].d_ticket, fx[0].d_lpt_state, M, kH, kI, kSMs, cl.streams[0], -1, nullptr, -1, sink);
        if (mode == 0) {
            ds41_ring_wait_bf16ag_1thread_kernel<<<1, 32, 0, cl.streams[0]>>>(ctrl, num_elems, 40000000u, 0ull, ds);
            CHECK_CUDA(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                true, ctrl, ds, 0ull,
                fx[0].d_h4_in, fx[0].d_hc_post, fx[0].d_hc_comb, fx[0].d_next_pre_mix, fx[0].d_next_norm_w,
                fx[0].d_h4_out, fx[0].d_out_rsqrt, fx[0].d_x_out, fx[0].d_ep_fp8, fx[0].d_ep_sc,
                fx[0].d_pdl_scratch, M, kH, kRmsNormEps, cl.streams[0]));
        } else {
            ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
                dim3(1u), dim3(32u), 0u, cl.streams[0],
                ds41_ring_wormhole_2wave_wait_1warp_kernel<true>,
                ctrl, ds, 0ull, 40000000u,
                static_cast<const void*>(nullptr), size_t(0),
                static_cast<const void*>(nullptr), size_t(0),
                    static_cast<ds41::l2pf_windows::PostCursor*>(nullptr));
            CHECK_CUDA(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                true, ctrl, ds, 0ull,
                fx[0].d_h4_in, fx[0].d_hc_post, fx[0].d_hc_comb, fx[0].d_next_pre_mix, fx[0].d_next_norm_w,
                fx[0].d_h4_out, fx[0].d_out_rsqrt, fx[0].d_x_out, fx[0].d_ep_fp8, fx[0].d_ep_sc,
                fx[0].d_pdl_scratch, M, kH, kRmsNormEps, cl.streams[0], false, true));
        }
        CHECK_CUDA(cudaStreamEndCapture(cl.streams[0], &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        std::vector<uint16_t> first_h4(static_cast<size_t>(M) * 4u * kH);
        for (int step = 1; step <= 200; ++step) {
            CHECK_CUDA(cudaGraphLaunch(exec, cl.streams[0]));
            if (step == 1 || step == 50 || step == 100 || step == 199 || step == 200) {
                CHECK_CUDA(cudaStreamSynchronize(cl.streams[0]));
                CHECK(ring_host_load_acquire_u32(&cl.allocs[0].control_host()->fault) == 0u,
                      "fault during 200-step graph mode=%d step=%d", mode, step);
                std::vector<uint16_t> got_h4(first_h4.size());
                CHECK_CUDA(cudaMemcpy(got_h4.data(), fx[0].d_h4_out, got_h4.size() * 2u, cudaMemcpyDeviceToHost));
                if (step == 1) first_h4 = got_h4;
                else CHECK(got_h4 == first_h4, "200-step graph drift mode=%d step=%d", mode, step);
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(cl.streams[0]));

        uint32_t h_st[6] = {};
        CHECK_CUDA(cudaMemcpy(h_st, fx[0].d_lpt_state, sizeof(h_st), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 6; ++i) CHECK(h_st[i] == 0u, "lpt_state[%d] stuck = %u", i, h_st[i]);
        WormholeSharedWaveSync h_ws{};
        CHECK_CUDA(cudaMemcpy(&h_ws, cl.d_wave_sync[0], sizeof(h_ws), cudaMemcpyDeviceToHost));
        CHECK(h_ws.direct_mr_cta_done == 0u && h_ws.lpt_wh_wave_done[0] == 0u && h_ws.lpt_wh_wave_done[1] == 0u,
              "wave_sync counter stuck");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
    peers.stop();
    std::printf("  [PASS] 200-Step Unsplit Rank-0 CUDA Graph Replay (66+ ring wraps): 0 bit diffs & 0 stuck counters!\n");
}

// ============================================================================
// TEST 7: DS41_C1_RDMA_STRIPE — RedAsync W1W3/W2 + 3840 columns RS+AG + 1280 columns in one FP32
//   hop, M=4..8. Bit parity with the one-wave RSAG in both consumers, then graph replay.
// ============================================================================
struct StripeSync {
    cudaStream_t s_w2 = nullptr, s_aux = nullptr;
    cudaEvent_t  in = nullptr, csr = nullptr, shared = nullptr, w1w3 = nullptr, w2 = nullptr;
    void init() {
        CHECK_CUDA(cudaStreamCreateWithFlags(&s_w2, cudaStreamNonBlocking));
        CHECK_CUDA(cudaStreamCreateWithFlags(&s_aux, cudaStreamNonBlocking));
        for (cudaEvent_t* e : {&in, &csr, &shared, &w1w3, &w2}) {
            CHECK_CUDA(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        }
    }
    void destroy() {
        for (cudaEvent_t e : {in, csr, shared, w1w3, w2}) cudaEventDestroy(e);
        cudaStreamDestroy(s_w2);
        cudaStreamDestroy(s_aux);
    }
};

void launch_stripe_producer(LiveRing4Cluster& cl, MoeRankFixture& f, StripeSync& sy, int r, int M) {
    cudaStream_t s = cl.streams[r];
    LptDirectMrSink sink{};
    sink.mode      = LptDirectMrMode::WORMHOLE_2WAVE;
    sink.ring_ctrl = cl.allocs[r].control_dev();
    sink.ring_ds   = cl.allocs[r].dev_state();
    sink.wave_sync = cl.d_wave_sync[r];
    sink.flags     = kRingFlagRsbalDualRail | kRingFlagInlineHint;
    sink.M         = M;
    sink.w0_cols   = static_cast<int>(kRingWormhole2WaveStripeW0Cols);
    CHECK_CUDA(cudaEventRecord(sy.in, s));
    CHECK_CUDA(cudaStreamWaitEvent(sy.s_aux, sy.in, 0));
    CHECK_CUDA(cudaEventRecord(sy.shared, sy.s_aux));
    bool fatal = false;
    const LptPdlRedAsyncCtx ctx{sy.s_w2, sy.csr, sy.shared, sy.w1w3, sy.w2, &fatal};
    // The join callback fails, so a silent fallback to the ordinary split cannot pass.
    const bool ok = launch_decode_moe_lpt_ordered(true, [] { return false; },
        f.d_act_fp8, f.d_act_sc, f.d_expert_rows, f.d_pair_rw, f.d_pair_slot,
        f.d_expert_offs, f.d_active_exp, f.d_num_active,
        f.d_w1_ptrs, f.d_s1_ptrs, f.d_s1_offs, f.d_w3_ptrs, f.d_s3_ptrs, f.d_s3_offs,
        f.d_w2_ptrs, f.d_s2_ptrs, f.d_s2_offs, f.d_moe_act_fp8, f.d_moe_act_sc,
        f.d_shared_out, f.d_pair_out, f.d_moe_out, f.d_ticket, f.d_lpt_state,
        M, kH, kI, kSMs, s, /*pdl_override=*/1, nullptr, /*mode_override=*/0, sink, -1, -1, -1,
        ds41::c1::Options{true, true}, ctx);
    CHECK(ok && !fatal, "striped RedAsync launch M=%d r=%d", M, r);
}

void finish_stripe_fused(LiveRing4Cluster& cl, MoeRankFixture& f, int r, int M) {
    auto* ctrl = cl.allocs[r].control_dev();
    auto* ds   = cl.allocs[r].dev_state();
    ds41_ring_wormhole_2wave_wait_1warp_kernel<false><<<1, 32, 0, cl.streams[r]>>>(ctrl, ds);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
        true, ctrl, ds, 0ull, f.d_h4_in, f.d_hc_post, f.d_hc_comb, f.d_next_pre_mix, f.d_next_norm_w,
        f.d_h4_out, f.d_out_rsqrt, f.d_x_out, f.d_ep_fp8, f.d_ep_sc, f.d_pdl_scratch,
        M, kH, kRmsNormEps, cl.streams[r], false, /*wormhole_2wave=*/true, /*stripe_tail=*/true));
}

void check_stripe_counters(LiveRing4Cluster& cl, MoeRankFixture& f, int r, int M) {
    std::vector<uint32_t> st(kLptStateU32Count);
    WormholeSharedWaveSync ws{};
    CHECK_CUDA(cudaMemcpy(st.data(), f.d_lpt_state, st.size() * 4u, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&ws, cl.d_wave_sync[r], sizeof(ws), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < st.size(); ++i) CHECK(st[i] == 0u, "stripe lpt_state[%zu]=%u M=%d r=%d", i, st[i], M, r);
    CHECK(ws.lpt_wh_wave_done[0] == 0u && ws.lpt_wh_wave_done[1] == 0u, "stripe wave count stuck M=%d r=%d", M, r);
}

void test_c1_rdma_stripe(LiveRing4Cluster& cl, std::array<MoeRankFixture, 4>& fx) {
    std::printf("[TEST 7] DS41_C1_RDMA_STRIPE: RedAsync + 3840 (RS+AG) + 1280 (one FP32 hop), M=4..8\n");
    CHECK_CUDA(prepare_c1_pdl_redasync_kernels(/*stripe=*/true));
    std::array<StripeSync, 4> sy;
    for (auto& y : sy) y.init();
    auto grab = [](auto& v, const void* d) {
        CHECK_CUDA(cudaMemcpy(v.data(), d, v.size() * sizeof(v[0]), cudaMemcpyDeviceToHost));
    };
    for (int M = 4; M <= 8; ++M) {
        const size_t n = static_cast<size_t>(M) * kH;
        const CsrRouting csr = build_zipf_routing(M, MoeRankFixture::kE, 1790u + static_cast<uint32_t>(M));
        // Reference: one-wave RSAG of the same rows, through both consumers.
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = cl.allocs[r].control_dev();
            auto* ds   = cl.allocs[r].dev_state();
            auto& f = fx[r];
            f.upload_routing(csr, cl.streams[r]);
            launch_decode_moe_lpt_fused(
                f.d_act_fp8, f.d_act_sc, f.d_expert_rows, f.d_pair_rw, f.d_pair_slot,
                f.d_expert_offs, f.d_active_exp, f.d_num_active,
                f.d_w1_ptrs, f.d_s1_ptrs, f.d_s1_offs, f.d_w3_ptrs, f.d_s3_ptrs, f.d_s3_offs,
                f.d_w2_ptrs, f.d_s2_ptrs, f.d_s2_offs, f.d_moe_act_fp8, f.d_moe_act_sc,
                f.d_shared_out, f.d_pair_out, f.d_moe_out_ref, f.d_ticket, f.d_lpt_state,
                M, kH, kI, kSMs, cl.streams[r]);
            ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, cl.streams[r]>>>(ctrl, ds);
            ds41_ring_stage_tx_f32_kernel<<<32, 256, 0, cl.streams[r]>>>(ctrl, f.d_moe_out_ref, n, ds);
            ds41_ring_signal_ready_kernel<<<1, 1, 0, cl.streams[r]>>>(
                ctrl, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, n, 4u,
                kRingFlagRsbalDualRail | kRingFlagInlineHint, ds);
        }
        cl.sync_all_streams("T7_ref_tx");
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = cl.allocs[r].control_dev();
            auto* ds   = cl.allocs[r].dev_state();
            auto& f = fx[r];
            ds41_ring_wait_bf16ag_1thread_kernel<<<1, 32, 0, cl.streams[r]>>>(ctrl, n, 40000000u, 0ull, ds);
            ds41_ring_unpack_bf16ag_vec_kernel<<<32, 256, 0, cl.streams[r]>>>(ctrl, f.d_moe_out_ref, nullptr, n, 0ull, ds);
            CHECK_CUDA(ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                false, ctrl, ds, 0ull, f.d_h4_in, f.d_hc_post, f.d_hc_comb, f.d_next_pre_mix, f.d_next_norm_w,
                f.d_h4_out, f.d_out_rsqrt, f.d_x_out, f.d_ep_fp8, f.d_ep_sc, f.d_pdl_scratch,
                M, kH, kRmsNormEps, cl.streams[r]));
        }
        cl.sync_all_streams("T7_ref");
        std::vector<uint16_t> ref_h4(n * 4u), h4(n * 4u);
        std::vector<uint8_t>  ref_fp8(n), fp8(n), ref_sc(n / 32u), sc(n / 32u);
        std::vector<uint32_t> ref_f32(n), f32(n), ref_rs(static_cast<size_t>(M)), rs(static_cast<size_t>(M));
        grab(ref_h4, fx[0].d_h4_out); grab(ref_fp8, fx[0].d_ep_fp8); grab(ref_sc, fx[0].d_ep_sc);
        grab(ref_f32, fx[0].d_moe_out_ref); grab(ref_rs, fx[0].d_out_rsqrt);

        for (bool fused : {true, false}) {
            for (int r = 0; r < 4; ++r) {
                CHECK_CUDA(cudaMemsetAsync(fx[r].d_h4_out, 0, ref_h4.size() * 2u, cl.streams[r]));
                CHECK_CUDA(cudaMemsetAsync(fx[r].d_ep_fp8, 0, n, cl.streams[r]));
                CHECK_CUDA(cudaMemsetAsync(fx[r].d_moe_out, 0, n * 4u, cl.streams[r]));
                launch_stripe_producer(cl, fx[r], sy[r], r, M);
            }
            cl.sync_all_streams("T7_stripe_tx");
            for (int r = 0; r < 4; ++r) {
                if (fused) {
                    finish_stripe_fused(cl, fx[r], r, M);
                } else {
                    CHECK_CUDA(launch_ring_wormhole_2wave_wait_and_unpack(
                        cl.allocs[r].control_dev(), cl.allocs[r].dev_state(), nullptr, fx[r].d_moe_out, M,
                        cl.streams[r], 0ull, false, nullptr, 0u, nullptr, 0u, nullptr, nullptr, /*stripe_tail=*/true));
                }
            }
            cl.sync_all_streams("T7_stripe");
            for (int r = 0; r < 4; ++r) {
                if (fused) {
                    grab(h4, fx[r].d_h4_out); grab(fp8, fx[r].d_ep_fp8); grab(sc, fx[r].d_ep_sc); grab(rs, fx[r].d_out_rsqrt);
                    CHECK(h4 == ref_h4 && fp8 == ref_fp8 && sc == ref_sc && rs == ref_rs, "stripe fused bits M=%d r=%d", M, r);
                } else {
                    grab(f32, fx[r].d_moe_out);
                    CHECK(f32 == ref_f32, "stripe unpack bits M=%d r=%d", M, r);
                }
                check_stripe_counters(cl, fx[r], r, M);
            }
        }
    }
    std::printf("  [PASS] stripe: 0 bit diffs, fused and unfused, M=4..8, 4 ranks\n");

    PeerMirrorDriver peers(cl);
    for (int M : {4, 6, 8}) {
        const CsrRouting csr = build_zipf_routing(M, MoeRankFixture::kE, 1810u + static_cast<uint32_t>(M));
        fx[0].upload_routing(csr, cl.streams[0]);
        CHECK_CUDA(cudaStreamSynchronize(cl.streams[0]));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(cl.streams[0], cudaStreamCaptureModeRelaxed));
        launch_stripe_producer(cl, fx[0], sy[0], 0, M);
        finish_stripe_fused(cl, fx[0], 0, M);
        CHECK_CUDA(cudaStreamEndCapture(cl.streams[0], &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        std::vector<uint16_t> first(static_cast<size_t>(M) * 4u * kH), got(first.size());
        for (int step = 1; step <= 200; ++step) {
            CHECK_CUDA(cudaGraphLaunch(exec, cl.streams[0]));
            if (step != 1 && step % 20 != 0) continue;
            CHECK_CUDA(cudaStreamSynchronize(cl.streams[0]));
            CHECK(ring_host_load_acquire_u32(&cl.allocs[0].control_host()->fault) == 0u, "stripe graph fault M=%d step=%d", M, step);
            grab(got, fx[0].d_h4_out);
            if (step == 1) first = got;
            CHECK(got == first, "stripe graph drift M=%d step=%d", M, step);
        }
        check_stripe_counters(cl, fx[0], 0, M);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
    peers.stop();
    for (auto& y : sy) y.destroy();
    std::printf("  [PASS] stripe: 200-step graph replay at M=4,6,8, no drift, all counters back to 0\n");
}

// ============================================================================
// TEST 6: Cold-L2 GB10 40-Layer Silicon Benchmarks (Unsplit Rank-0 CUDA-Graph)
// ============================================================================
void run_cold_l2_benchmarks(LiveRing4Cluster& cl, std::array<MoeRankFixture, 4>& fx) {
    std::printf("\n[BENCH] Cold-L2 GB10 40-Layer Projected Silicon Latency (Unsplit Rank-0 CUDA-Graph, 24 MiB L2 flushed)\n");
    constexpr size_t kFlushBytes = 32u * 1024u * 1024u;
    uint4* d_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_flush, kFlushBytes));
    CHECK_CUDA(cudaMemset(d_flush, 1, kFlushBytes));
    PeerMirrorDriver peers(cl);

    auto bench_4rank_graph = [&](auto&& record_fn, int warmup, int iters) -> double {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(cl.streams[0], cudaStreamCaptureModeRelaxed));
        record_fn(0, cl.streams[0]);
        CHECK_CUDA(cudaStreamEndCapture(cl.streams[0], &g));
        CHECK_CUDA(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        for (int i = 0; i < warmup; ++i) {
            l2_flush_kernel<<<96, 256, 0, cl.streams[0]>>>(d_flush, kFlushBytes / 16u, static_cast<uint32_t>(i));
            CHECK_CUDA(cudaStreamSynchronize(cl.streams[0]));
            CHECK_CUDA(cudaGraphLaunch(ge, cl.streams[0]));
            CHECK_CUDA(cudaStreamSynchronize(cl.streams[0]));
        }
        std::vector<double> us_samples;
        us_samples.reserve(static_cast<size_t>(iters));
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        for (int i = 0; i < iters; ++i) {
            l2_flush_kernel<<<96, 256, 0, cl.streams[0]>>>(d_flush, kFlushBytes / 16u, static_cast<uint32_t>(i + 100));
            CHECK_CUDA(cudaStreamSynchronize(cl.streams[0]));
            CHECK_CUDA(cudaEventRecord(ev0, cl.streams[0]));
            CHECK_CUDA(cudaGraphLaunch(ge, cl.streams[0]));
            CHECK_CUDA(cudaEventRecord(ev1, cl.streams[0]));
            CHECK_CUDA(cudaStreamSynchronize(cl.streams[0]));
            CHECK(ring_host_load_acquire_u32(&cl.allocs[0].control_host()->fault) == 0u, "bench fault");
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            us_samples.push_back(static_cast<double>(ms) * 1000.0);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
        std::sort(us_samples.begin(), us_samples.end());
        return us_samples[us_samples.size() / 2];
    };

    // --- Benchmark 1: MoE LPT-1K (M=4,6,7,8: 17D-A vs Baseline vs 17D-B Asym 4096+1024; M=9..32: 17D-B 2560+2560 vs Baseline & P15I+4W) ---
    for (uint32_t wire_us : {0u, 8u}) {
        cl.fabric.set_simulated_wire_delay_us(wire_us);
        std::printf("\n  --- MoE Sublayer + Comm + Epilogue (simulated per-write RoCE delay = %u us) ---\n", wire_us);
        std::printf("  %3s | %10s | %10s | %10s | %10s | %10s\n",
                    "M", "Base(us)", "17D-A(us)", "17D-B(us)", "P15I+4W", "40L Delta");
        for (int M : {4, 6, 7, 8, 9, 12, 16, 24, 32}) {
            const CsrRouting csr = build_zipf_routing(M, MoeRankFixture::kE, 1788u);
            for (int r = 0; r < 4; ++r) fx[r].upload_routing(csr, cl.streams[r]);
            cl.sync_all_streams();
            const size_t num_elems = static_cast<size_t>(M) * kH;
            const uint32_t flags = kRingFlagRsbalDualRail | kRingFlagInlineHint;
            const bool use_mhc = (M <= ds41::pdl_epilogue::kPdlMaxM);

            // Baseline: LPT-1K + stage + signal + wait + mHC/unpack
            const double base_us = bench_4rank_graph([&](int r, cudaStream_t s) {
                auto* ctrl = cl.allocs[r].control_dev();
                auto* ds   = cl.allocs[r].dev_state();
                launch_decode_moe_lpt_fused(
                    fx[r].d_act_fp8, fx[r].d_act_sc,
                    fx[r].d_expert_rows, fx[r].d_pair_rw, fx[r].d_pair_slot,
                    fx[r].d_expert_offs, fx[r].d_active_exp, fx[r].d_num_active,
                    fx[r].d_w1_ptrs, fx[r].d_s1_ptrs, fx[r].d_s1_offs,
                    fx[r].d_w3_ptrs, fx[r].d_s3_ptrs, fx[r].d_s3_offs,
                    fx[r].d_w2_ptrs, fx[r].d_s2_ptrs, fx[r].d_s2_offs,
                    fx[r].d_moe_act_fp8, fx[r].d_moe_act_sc,
                    fx[r].d_shared_out, fx[r].d_pair_out, fx[r].d_moe_out_ref,
                    fx[r].d_ticket, fx[r].d_lpt_state, M, kH, kI, kSMs, s);
                ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, s>>>(ctrl, ds);
                ds41_ring_stage_tx_f32_kernel<<<32, 256, 0, s>>>(ctrl, fx[r].d_moe_out_ref, num_elems, ds);
                ds41_ring_signal_ready_kernel<<<1, 1, 0, s>>>(ctrl, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, num_elems, 4u, flags, ds);
                ds41_ring_wait_bf16ag_1thread_kernel<<<1, 32, 0, s>>>(ctrl, num_elems, 40000000u, 0ull, ds);
                if (use_mhc) {
                    (void)ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                        true, ctrl, ds, 0ull, fx[r].d_h4_in, fx[r].d_hc_post, fx[r].d_hc_comb,
                        fx[r].d_next_pre_mix, fx[r].d_next_norm_w, fx[r].d_h4_out, fx[r].d_out_rsqrt,
                        fx[r].d_x_out, fx[r].d_ep_fp8, fx[r].d_ep_sc, fx[r].d_pdl_scratch, M, kH, kRmsNormEps, s);
                } else {
                    ds41_ring_unpack_bf16ag_vec_kernel<<<32, 256, 0, s>>>(ctrl, fx[r].d_moe_out_ref, nullptr, num_elems, 0ull, ds);
                }
            }, 3, 15);

            // 17D-A: 1-Wave Direct-MR LPT-1K
            const double dmr1w_us = bench_4rank_graph([&](int r, cudaStream_t s) {
                auto* ctrl = cl.allocs[r].control_dev();
                auto* ds   = cl.allocs[r].dev_state();
                LptDirectMrSink sink{};
                sink.mode = LptDirectMrMode::DIRECT_MR_1WAVE;
                sink.ring_ctrl = ctrl; sink.ring_ds = ds;
                sink.op = GpuDirectRingOp::RS_F32_AG_BF16_2ROUND;
                sink.flags = flags;
                sink.M = M;
                launch_decode_moe_lpt_fused(
                    fx[r].d_act_fp8, fx[r].d_act_sc,
                    fx[r].d_expert_rows, fx[r].d_pair_rw, fx[r].d_pair_slot,
                    fx[r].d_expert_offs, fx[r].d_active_exp, fx[r].d_num_active,
                    fx[r].d_w1_ptrs, fx[r].d_s1_ptrs, fx[r].d_s1_offs,
                    fx[r].d_w3_ptrs, fx[r].d_s3_ptrs, fx[r].d_s3_offs,
                    fx[r].d_w2_ptrs, fx[r].d_s2_ptrs, fx[r].d_s2_offs,
                    fx[r].d_moe_act_fp8, fx[r].d_moe_act_sc,
                    fx[r].d_shared_out, fx[r].d_pair_out, fx[r].d_moe_out,
                    fx[r].d_ticket, fx[r].d_lpt_state, M, kH, kI, kSMs, s, -1, nullptr, -1, sink);
                ds41_ring_wait_bf16ag_1thread_kernel<<<1, 32, 0, s>>>(ctrl, num_elems, 40000000u, 0ull, ds);
                if (use_mhc) {
                    (void)ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                        true, ctrl, ds, 0ull, fx[r].d_h4_in, fx[r].d_hc_post, fx[r].d_hc_comb,
                        fx[r].d_next_pre_mix, fx[r].d_next_norm_w, fx[r].d_h4_out, fx[r].d_out_rsqrt,
                        fx[r].d_x_out, fx[r].d_ep_fp8, fx[r].d_ep_sc, fx[r].d_pdl_scratch, M, kH, kRmsNormEps, s);
                } else {
                    ds41_ring_unpack_bf16ag_vec_kernel<<<32, 256, 0, s>>>(ctrl, fx[r].d_moe_out, nullptr, num_elems, 0ull, ds);
                }
            }, 3, 15);

            // 17D-B: 2-Wave Wormhole LPT-1K (4096+1024 for M=6..8, 2560+2560 for M=9..32)
            double wh2w_us = -1.0;
            if (M >= 6) {
                const uint32_t w0 = (M <= 8) ? 4096u : 2560u;
                wh2w_us = bench_4rank_graph([&](int r, cudaStream_t s) {
                    auto* ctrl = cl.allocs[r].control_dev();
                    auto* ds   = cl.allocs[r].dev_state();
                    LptDirectMrSink sink{};
                    sink.mode = LptDirectMrMode::WORMHOLE_2WAVE;
                    sink.ring_ctrl = ctrl; sink.ring_ds = ds; sink.wave_sync = cl.d_wave_sync[r];
                    sink.flags = flags; sink.M = M; sink.w0_cols = static_cast<int>(w0);
                    launch_decode_moe_lpt_fused(
                        fx[r].d_act_fp8, fx[r].d_act_sc,
                        fx[r].d_expert_rows, fx[r].d_pair_rw, fx[r].d_pair_slot,
                        fx[r].d_expert_offs, fx[r].d_active_exp, fx[r].d_num_active,
                        fx[r].d_w1_ptrs, fx[r].d_s1_ptrs, fx[r].d_s1_offs,
                        fx[r].d_w3_ptrs, fx[r].d_s3_ptrs, fx[r].d_s3_offs,
                        fx[r].d_w2_ptrs, fx[r].d_s2_ptrs, fx[r].d_s2_offs,
                        fx[r].d_moe_act_fp8, fx[r].d_moe_act_sc,
                        fx[r].d_shared_out, fx[r].d_pair_out, fx[r].d_moe_out,
                        fx[r].d_ticket, fx[r].d_lpt_state, M, kH, kI, kSMs, s, -1, nullptr, -1, sink);
                    if (use_mhc) {
                        ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
                            dim3(1u), dim3(32u), 0u, s,
                            ds41_ring_wormhole_2wave_wait_1warp_kernel<true>,
                            ctrl, ds, 0ull, 40000000u,
                            static_cast<const void*>(nullptr), size_t(0),
                            static_cast<const void*>(nullptr), size_t(0),
                    static_cast<ds41::l2pf_windows::PostCursor*>(nullptr));
                        (void)ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                            true, ctrl, ds, 0ull, fx[r].d_h4_in, fx[r].d_hc_post, fx[r].d_hc_comb,
                            fx[r].d_next_pre_mix, fx[r].d_next_norm_w, fx[r].d_h4_out, fx[r].d_out_rsqrt,
                            fx[r].d_x_out, fx[r].d_ep_fp8, fx[r].d_ep_sc, fx[r].d_pdl_scratch, M, kH, kRmsNormEps, s, false, true);
                    } else {
                        launch_ring_wormhole_2wave_wait_and_unpack(ctrl, ds, nullptr, fx[r].d_moe_out, M, s, 0ull, false);
                    }
                }, 3, 15);
            }

            // Old M=9..32 production baseline: P15I (unfused W1W3 + 4-Wave Wormhole W2)
            double p15i_4w_us = -1.0;
            if (M >= 9) {
                p15i_4w_us = bench_4rank_graph([&](int r, cudaStream_t s) {
                    auto* ctrl = cl.allocs[r].control_dev();
                    auto* ds   = cl.allocs[r].dev_state();
                    cudaMemsetAsync(fx[r].d_work_ctr, 0, 2u * sizeof(uint32_t), s);
                    launch_ring_wormhole_begin_op(ctrl, ds, GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16, M, flags, s, false);
                    ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                        fx[r].d_act_fp8, fx[r].d_act_sc, fx[r].d_expert_rows, fx[r].d_pair_rw,
                        fx[r].d_expert_offs, fx[r].d_active_exp,
                        fx[r].d_w1_ptrs, fx[r].d_s1_ptrs, fx[r].d_s1_offs,
                        fx[r].d_w3_ptrs, fx[r].d_s3_ptrs, fx[r].d_s3_offs,
                        fx[r].d_moe_act_fp8, fx[r].d_moe_act_sc, M, kH, kI, kSMs,
                        fx[r].d_num_active, fx[r].d_work_ctr + 0, s);
                    launch_decode_w2_wormhole_p15o<WormholeTxLayout::WAVE_SUBQ_MAJOR>(
                        fx[r].d_moe_act_fp8, fx[r].d_moe_act_sc, fx[r].d_expert_offs, fx[r].d_active_exp, fx[r].d_num_active,
                        fx[r].d_w2_ptrs, fx[r].d_s2_ptrs, fx[r].d_s2_offs,
                        fx[r].d_expert_rows, fx[r].d_pair_slot, fx[r].d_shared_out,
                        fx[r].d_moe_out, fx[r].d_ticket, fx[r].d_work_ctr + 1,
                        M, kI, kH, kSMs, s, ctrl, ds, cl.d_wave_sync[r], false);
                    if (use_mhc) {
                        ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
                            dim3(1u), dim3(32u), 0u, s,
                            ds41_ring_wormhole_wait_waves_1warp_kernel<true>,
                            ctrl, ds, 0ull, 40000000u,
                            static_cast<const void*>(nullptr), size_t(0),
                            static_cast<const void*>(nullptr), size_t(0));
                        (void)ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                            true, ctrl, ds, 0ull, fx[r].d_h4_in, fx[r].d_hc_post, fx[r].d_hc_comb,
                            fx[r].d_next_pre_mix, fx[r].d_next_norm_w, fx[r].d_h4_out, fx[r].d_out_rsqrt,
                            fx[r].d_x_out, fx[r].d_ep_fp8, fx[r].d_ep_sc, fx[r].d_pdl_scratch, M, kH, kRmsNormEps, s, true, false);
                    } else {
                        launch_ring_wormhole_wait_and_unpack(ctrl, ds, nullptr, fx[r].d_moe_out, M, s, 0ull, false);
                    }
                }, 3, 15);
            }

            const double best_17d = (M >= 9) ? wh2w_us : dmr1w_us;
            const double prev_prod = (M >= 9) ? p15i_4w_us : base_us;
            const double delta_40l_ms = (best_17d - prev_prod) * 40.0 / 1000.0;
            std::printf("  %3d | %10.1f | %10.1f | %10.1f | %10.1f | %+8.3f ms\n",
                        M, base_us, dmr1w_us, wh2w_us, p15i_4w_us, delta_40l_ms);
        }
    }

    // --- Benchmark 2: Part 17D-C Direct-MR QKV AG & Part 17D-A wo_b (wire_delay = 0 us) ---
    cl.fabric.set_simulated_wire_delay_us(0u);
    {
        constexpr int kMaxM = 32;
        uint8_t *d_a = nullptr, *d_as = nullptr, *d_wq = nullptr, *d_wqs = nullptr, *d_wkv = nullptr, *d_wkvs = nullptr;
        __nv_bfloat16 *d_qn = nullptr, *d_kvn = nullptr;
        int32_t* d_pos = nullptr;
        float* d_freqs = nullptr;
        CHECK_CUDA(cudaMalloc(&d_a, static_cast<size_t>(kMaxM) * kH));
        CHECK_CUDA(cudaMalloc(&d_as, static_cast<size_t>(kMaxM) * (kH / 32)));
        CHECK_CUDA(cudaMalloc(&d_wq, static_cast<size_t>(kQLoraRank) * kH));
        CHECK_CUDA(cudaMalloc(&d_wqs, static_cast<size_t>(kQLoraRank) * (kH / 32)));
        CHECK_CUDA(cudaMalloc(&d_wkv, static_cast<size_t>(kHeadDim) * kH));
        CHECK_CUDA(cudaMalloc(&d_wkvs, static_cast<size_t>(kHeadDim) * (kH / 32)));
        CHECK_CUDA(cudaMalloc(&d_qn, kQLoraRank * 2u));
        CHECK_CUDA(cudaMalloc(&d_kvn, kHeadDim * 2u));
        CHECK_CUDA(cudaMalloc(&d_pos, kMaxM * 4u));
        CHECK_CUDA(cudaMalloc(&d_freqs, 32u * 4u));
        CHECK_CUDA(cudaMemset(d_a, 0x38, static_cast<size_t>(kMaxM) * kH));
        CHECK_CUDA(cudaMemset(d_as, 127, static_cast<size_t>(kMaxM) * (kH / 32)));
        CHECK_CUDA(cudaMemset(d_wq, 0x38, static_cast<size_t>(kQLoraRank) * kH));
        CHECK_CUDA(cudaMemset(d_wqs, 127, static_cast<size_t>(kQLoraRank) * (kH / 32)));
        CHECK_CUDA(cudaMemset(d_wkv, 0x38, static_cast<size_t>(kHeadDim) * kH));
        CHECK_CUDA(cudaMemset(d_wkvs, 127, static_cast<size_t>(kHeadDim) * (kH / 32)));
        CHECK_CUDA(cudaMemset(d_qn, 0x3F, kQLoraRank * 2u));
        CHECK_CUDA(cudaMemset(d_kvn, 0x3F, kHeadDim * 2u));
        CHECK_CUDA(cudaMemset(d_pos, 0, kMaxM * 4u));
        CHECK_CUDA(cudaMemset(d_freqs, 0, 32u * 4u));

        std::array<__nv_bfloat16*, 4> d_tx{}, d_ag{}, d_qr{}, d_kv{};
        std::array<uint8_t*, 4> d_qfp8{}, d_qsc{};
        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaMalloc(&d_tx[r], static_cast<size_t>(kMaxM) * (kQrLoc + kKvLoc) * 2u));
            CHECK_CUDA(cudaMalloc(&d_ag[r], static_cast<size_t>(4 * kMaxM) * (kQrLoc + kKvLoc) * 2u));
            CHECK_CUDA(cudaMalloc(&d_qr[r], static_cast<size_t>(kMaxM) * kQLoraRank * 2u));
            CHECK_CUDA(cudaMalloc(&d_kv[r], static_cast<size_t>(kMaxM) * kHeadDim * 2u));
            CHECK_CUDA(cudaMalloc(&d_qfp8[r], static_cast<size_t>(kMaxM) * kQLoraRank));
            CHECK_CUDA(cudaMalloc(&d_qsc[r], static_cast<size_t>(kMaxM) * (kQLoraRank / 32)));
        }

        std::printf("\n  --- Part 17D-C: Direct-MR QKV AG + Post-Norms (cold-L2, wire_delay = 0 us) ---\n");
        std::printf("  %3s | %10s | %10s | %10s\n", "M", "Base(us)", "17D-C(us)", "40L Delta");
        for (int M : {4, 6, 8, 16, 32}) {
            const size_t epr = static_cast<size_t>(M) * static_cast<size_t>(kQrLoc + kKvLoc);
            const uint32_t flags = kRingFlagRsbalDualRail | kRingFlagInlineHint;
            const double base_us = bench_4rank_graph([&](int r, cudaStream_t s) {
                auto* ctrl = cl.allocs[r].control_dev();
                auto* ds   = cl.allocs[r].dev_state();
                ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
                    d_a, d_as, d_wq, d_wqs, d_wkv, d_wkvs, d_tx[r],
                    M, kQrLoc, kKvLoc, kH, r * kQrLoc, r * kKvLoc, s);
                ds41_ring_stage_and_signal_bf16_kernel<<<1, 512, 0, s>>>(
                    ctrl, d_tx[r], GpuDirectRingOp::ALLGATHER_BF16_1HOP, epr, flags, ds);
                ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernel<<<1, 512, 0, s>>>(
                    ctrl, d_ag[r], epr, epr, 1ull, 0ull, 40000000u, 0ull, ds);
                ds41::decode_fused::launch_fused_qkv_post_norms_p12(
                    d_ag[r], d_qr[r], d_kv[r], d_qn, ds41::pack::DTYPE_BF16, d_kvn, ds41::pack::DTYPE_BF16,
                    d_pos, d_freqs, d_qfp8[r], d_qsc[r], M, kRmsNormEps, s);
            }, 3, 15);
            const double dmr_us = bench_4rank_graph([&](int r, cudaStream_t s) {
                auto* ctrl = cl.allocs[r].control_dev();
                auto* ds   = cl.allocs[r].dev_state();
                ds41::decode_fused::QkvDirectMrSink qkv_sink{ctrl, ds, cl.d_wave_sync[r], flags};
                ds41::decode_fused::launch_fused_qkv_shard_mxfp8_p12(
                    d_a, d_as, d_wq, d_wqs, d_wkv, d_wkvs, d_tx[r],
                    M, kQrLoc, kKvLoc, kH, r * kQrLoc, r * kKvLoc, s, -1, qkv_sink);
                ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, s>>>(ctrl, epr * 2u, 40000000u, 0ull, ds);
                ds41::decode_fused::launch_fused_qkv_post_norms_p12(
                    nullptr, d_qr[r], d_kv[r], d_qn, ds41::pack::DTYPE_BF16, d_kvn, ds41::pack::DTYPE_BF16,
                    d_pos, d_freqs, d_qfp8[r], d_qsc[r], M, kRmsNormEps, s, -1, ctrl, ds);
            }, 3, 15);
            std::printf("  %3d | %10.1f | %10.1f | %+8.3f ms\n", M, base_us, dmr_us, (dmr_us - base_us) * 40.0 / 1000.0);
        }

        cudaFree(d_a); cudaFree(d_as); cudaFree(d_wq); cudaFree(d_wqs); cudaFree(d_wkv); cudaFree(d_wkvs);
        cudaFree(d_qn); cudaFree(d_kvn); cudaFree(d_pos); cudaFree(d_freqs);
        for (int r = 0; r < 4; ++r) {
            cudaFree(d_tx[r]); cudaFree(d_ag[r]); cudaFree(d_qr[r]);
            cudaFree(d_kv[r]); cudaFree(d_qfp8[r]); cudaFree(d_qsc[r]);
        }
    }

    // --- Benchmark 3: Part 17D-A wo_b 1-Wave Direct-MR vs Baseline Stage+Signal (M=4,6,7,8) ---
    {
        constexpr int kMaxM = 8;
        std::array<uint8_t*, 4> d_mid{}, d_ms{}, d_w{}, d_ws{};
        std::array<float*, 4> d_out{};
        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaMalloc(&d_mid[r], static_cast<size_t>(kMaxM) * kWobK));
            CHECK_CUDA(cudaMalloc(&d_ms[r], static_cast<size_t>(kMaxM) * (kWobK / 32)));
            CHECK_CUDA(cudaMalloc(&d_w[r], static_cast<size_t>(kH) * kWobK));
            CHECK_CUDA(cudaMalloc(&d_ws[r], static_cast<size_t>(kH) * (kWobK / 32)));
            CHECK_CUDA(cudaMalloc(&d_out[r], static_cast<size_t>(kMaxM) * kH * 4u));
            CHECK_CUDA(cudaMemset(d_mid[r], 0x38, static_cast<size_t>(kMaxM) * kWobK));
            CHECK_CUDA(cudaMemset(d_ms[r], 127, static_cast<size_t>(kMaxM) * (kWobK / 32)));
            CHECK_CUDA(cudaMemset(d_w[r], 0x38, static_cast<size_t>(kH) * kWobK));
            CHECK_CUDA(cudaMemset(d_ws[r], 127, static_cast<size_t>(kH) * (kWobK / 32)));
        }
        std::printf("\n  --- Part 17D-A: wo_b 1-Wave Direct-MR + mHC Epilogue (cold-L2, wire_delay = 0 us) ---\n");
        std::printf("  %3s | %10s | %10s | %10s\n", "M", "Base(us)", "17D-A(us)", "40L Delta");
        for (int M : {4, 6, 7, 8}) {
            const size_t num_elems = static_cast<size_t>(M) * kH;
            const uint32_t flags = kRingFlagRsbalDualRail | kRingFlagInlineHint;
            const double base_us = bench_4rank_graph([&](int r, cudaStream_t s) {
                auto* ctrl = cl.allocs[r].control_dev();
                auto* ds   = cl.allocs[r].dev_state();
                ds41::decode_fused::launch_wo_b_p12(d_mid[r], d_ms[r], d_w[r], d_ws[r], d_out[r], M, kH, kWobK, 0, kWobK, s);
                ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, s>>>(ctrl, ds);
                ds41_ring_stage_tx_f32_kernel<<<32, 256, 0, s>>>(ctrl, d_out[r], num_elems, ds);
                ds41_ring_signal_ready_kernel<<<1, 1, 0, s>>>(ctrl, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, num_elems, 4u, flags, ds);
                ds41_ring_wait_bf16ag_1thread_kernel<<<1, 32, 0, s>>>(ctrl, num_elems, 40000000u, 0ull, ds);
                (void)ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                    true, ctrl, ds, 0ull, fx[r].d_h4_in, fx[r].d_hc_post, fx[r].d_hc_comb,
                    fx[r].d_next_pre_mix, fx[r].d_next_norm_w, fx[r].d_h4_out, fx[r].d_out_rsqrt,
                    fx[r].d_x_out, fx[r].d_ep_fp8, fx[r].d_ep_sc, fx[r].d_pdl_scratch, M, kH, kRmsNormEps, s);
            }, 3, 15);
            const double dmr_us = bench_4rank_graph([&](int r, cudaStream_t s) {
                auto* ctrl = cl.allocs[r].control_dev();
                auto* ds   = cl.allocs[r].dev_state();
                WormholeEpilogueSink sink{};
                sink.ring_ctrl = ctrl; sink.ring_ds = ds; sink.wave_sync = cl.d_wave_sync[r];
                sink.tx_layout = WormholeTxLayout::ROW_MAJOR;
                sink.direct_mr_op = GpuDirectRingOp::RS_F32_AG_BF16_2ROUND;
                sink.direct_mr_flags = flags; sink.direct_mr_1wave = true;
                ds41::decode_fused::launch_wo_b_p12(d_mid[r], d_ms[r], d_w[r], d_ws[r], d_out[r], M, kH, kWobK, 0, kWobK, s, -1, sink);
                ds41_ring_wait_bf16ag_1thread_kernel<<<1, 32, 0, s>>>(ctrl, num_elems, 40000000u, 0ull, ds);
                (void)ds41::pdl_epilogue::launch_ring_unpack_bf16ag_fused_mhc_epilogue(
                    true, ctrl, ds, 0ull, fx[r].d_h4_in, fx[r].d_hc_post, fx[r].d_hc_comb,
                    fx[r].d_next_pre_mix, fx[r].d_next_norm_w, fx[r].d_h4_out, fx[r].d_out_rsqrt,
                    fx[r].d_x_out, fx[r].d_ep_fp8, fx[r].d_ep_sc, fx[r].d_pdl_scratch, M, kH, kRmsNormEps, s);
            }, 3, 15);
            std::printf("  %3d | %10.1f | %10.1f | %+8.3f ms\n", M, base_us, dmr_us, (dmr_us - base_us) * 40.0 / 1000.0);
        }
        for (int r = 0; r < 4; ++r) {
            cudaFree(d_mid[r]); cudaFree(d_ms[r]); cudaFree(d_w[r]); cudaFree(d_ws[r]); cudaFree(d_out[r]);
        }
    }

    peers.stop();
    cudaFree(d_flush);
}

} // namespace

int main() {
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== Pass 17D GPU Verification & Silicon Benchmark on %s (sm_%d%d, %d SMs) ===\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    LiveRing4Cluster cl;
    cl.init();

    std::array<MoeRankFixture, 4> fx;
    for (int r = 0; r < 4; ++r) fx[r].init(r);

    for (bool split : {false, true}) test_part17d_a_lpt_1wave(cl, fx, split);
    test_part17d_a_wob_1wave(cl);
    for (bool split : {false, true}) test_part17d_b_lpt_2wave_wormhole(cl, fx, split);
    test_part17d_c_qkv_direct_mr(cl);
    test_200_step_cuda_graph_replay(cl, fx);
    test_c1_rdma_stripe(cl, fx);
    if (std::getenv("DS41_P17D_NO_BENCH")) return 0;
    run_cold_l2_benchmarks(cl, fx);

    for (int r = 0; r < 4; ++r) fx[r].destroy();
    cl.destroy();

    std::printf("\n=== ALL PASS 17D GPU TESTS PASSED (0 BIT DIFFS, 200-STEP CUDA GRAPH CLEAN) ===\n");
    return 0;
}
