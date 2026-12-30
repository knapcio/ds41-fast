#pragma once

#if defined(DS41_HAS_SPARKNET) && DS41_HAS_SPARKNET

#include "ds41_config.h"
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_numeric_guard.hpp"
#include "ds41_sparknet_config.hpp"
#include "ds41_tp4_runtime.hpp"
#include "ds41_tp_layout.hpp"

#include <sparknet_roce_mesh.h>
#include <sparknet_roce_proxy.h>

#if !defined(SPARKNET_ROCE_MESH_RELAY_SLOTS) || SPARKNET_ROCE_MESH_RELAY_SLOTS < 64
#error "ds41-fast requires dgx-spark-networking v0.7.0 or newer (SPARKNET_ROCE_MESH_RELAY_SLOTS >= 64)"
#endif

// Before v0.8.0 sparknet has no version macros.
#if defined(SPARKNET_VERSION_NUMBER)
#define DS41_SPARKNET_VERSION_NUMBER SPARKNET_VERSION_NUMBER
#define DS41_SPARKNET_VERSION_STRING SPARKNET_VERSION_STRING
#else
#define DS41_SPARKNET_VERSION_NUMBER 0
#define DS41_SPARKNET_VERSION_STRING "0.7.x"
#endif

// ABI numbers of the linked library and of the headers. Both are 0 for a release without them.
#if defined(SPARKNET_ROCE_MESH_ABI_VERSION)
#define DS41_SPARKNET_MESH_ABI() roce_mesh_abi_version()
#define DS41_SPARKNET_MESH_ABI_HEADER SPARKNET_ROCE_MESH_ABI_VERSION
#else
#define DS41_SPARKNET_MESH_ABI() 0
#define DS41_SPARKNET_MESH_ABI_HEADER 0
#endif
#if defined(SPARKNET_ROCE_ABI_VERSION)
#define DS41_SPARKNET_HOST_ABI() roce_abi_version()
#define DS41_SPARKNET_HOST_ABI_HEADER SPARKNET_ROCE_ABI_VERSION
#else
#define DS41_SPARKNET_HOST_ABI() 0
#define DS41_SPARKNET_HOST_ABI_HEADER 0
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include <cuda_bf16.h>

namespace ds41::sparknet_bridge {

// IRingTransport adapter backed by dgx-spark-networking's Direct-MR 4-node RoCE mesh
// (roce_mesh_t). Lets GpuDirectRingProxy execute all native ds41-fast GPU kernels,
// CUDA graphs, PDL mHC epilogues, 2/4-wave Wormhole RoCE, Direct-MR decode/QKV,
// prefill W2 Direct-MR band overlap, and fused Indexer A2A unmodified on both
// switchless tp4-ring (ring4=1) and switched K4 (ring4=0) fabrics.
class SparknetRingMesh final : public ds41::comm::IRingTransport {
public:
    SparknetRingMesh() = default;

    void bind(roce_mesh_t* mesh, int rank, size_t max_msg_bytes) noexcept {
        mesh_ = mesh;
        rank_ = rank;
        max_msg_bytes_ = max_msg_bytes;
        stats_ = ds41::comm::RingTransportStats{};
    }

    void reset() noexcept {
        mesh_ = nullptr;
        rank_ = -1;
        max_msg_bytes_ = 0u;
    }

    int rank() const noexcept override { return rank_; }
    int world_size() const noexcept override { return static_cast<int>(ds41::comm::kGpuDirectRingWorldSize); }
    size_t max_msg_bytes() const noexcept override { return max_msg_bytes_; }

    bool supports_direct_mr() const noexcept override {
        return mesh_ != nullptr && !roce_mesh_failed(mesh_);
    }

    bool is_ring4() const noexcept override {
        return mesh_ != nullptr && roce_mesh_is_ring4(mesh_) != 0;
    }

    bool exchange_round(const ds41::comm::RingPeerTransfer* xfers, size_t count) override {
        (void)xfers;
        (void)count;
        return false; // Always runs in Direct-MR mode.
    }

    bool post_direct_write_with_flag(
        int peer_rank,
        uint32_t rail,
        size_t local_data_off,
        size_t remote_data_off,
        size_t data_bytes,
        size_t remote_flag_off,
        uint64_t flag_val,
        uint64_t wr_id
    ) override {
        if (!mesh_) return false;
        return roce_mesh_post_direct_write(
            mesh_, peer_rank, rail,
            local_data_off, remote_data_off, data_bytes,
            remote_flag_off, flag_val, wr_id) == 0;
    }

    int poll_direct_send_cq(
        int peer_rank, uint32_t rail, uint64_t* wr_ids_out, int max_cqes
    ) override {
        if (!mesh_) return -1;
        return roce_mesh_poll_direct_send_cq(mesh_, peer_rank, rail, wr_ids_out, max_cqes);
    }

    void record_direct_stats(
        size_t wire_bytes, size_t r0_bytes, size_t r1_bytes, bool inline_hit, bool new_round
    ) noexcept override {
        stats_.exchanges_completed += 1u;
        stats_.total_tx_bytes      += wire_bytes;
        stats_.rail0_tx_bytes      += r0_bytes;
        stats_.rail1_tx_bytes      += r1_bytes;
        if (inline_hit) stats_.inline_tx_count += 1u;
        if (new_round)  stats_.rounds_completed += 1u;
    }

    ds41::comm::RingTransportStats stats() const noexcept override { return stats_; }

private:
    roce_mesh_t* mesh_ = nullptr;
    int rank_ = -1;
    size_t max_msg_bytes_ = 0u;
    ds41::comm::RingTransportStats stats_{};
};

class SparknetTransport {
public:
    static constexpr int kWorld = 4;
    static constexpr uint64_t kDefaultHostSlotBytes = 32ull * 1024ull * 1024ull;
    static constexpr uint64_t kDefaultTimeoutUs = 10000000ull; // 10 s
    // roce_mesh_post_ctrl_send() refuses larger packets without setting an error. Send those over TCP.
    static constexpr size_t kCtrlMaxPayloadBytes = SPARKNET_ROCE_MESH_CTRL_MAX_PAYLOAD;
    static_assert(SPARKNET_ROCE_MESH_CTRL_SLOTS > ds41::ctrl::kRdmaCtrlCreditWindow,
                  "the control credit window must stay smaller than sparknet's control ring");
    static_assert(SPARKNET_ROCE_MESH_CTRL_SLOTS >= ds41::ctrl::kRdmaCtrlRingSlots,
                  "sparknet's control ring must hold at least the full DS41 RDMA control burst ring");

    using AllgatherFn = std::function<bool(const void* local_in, void* out_all, size_t nbytes)>;

    SparknetTransport() = default;
    ~SparknetTransport() { shutdown(); }

    SparknetTransport(const SparknetTransport&) = delete;
    SparknetTransport& operator=(const SparknetTransport&) = delete;

    static bool requested_by_env() noexcept {
        const char* map_path = std::getenv("DS41_SPARKNET_MAP");
        const char* tr_env = std::getenv("DS41_TRANSPORT");
        if (map_path != nullptr && map_path[0] != '\0') return true;
        if (tr_env != nullptr && std::strcmp(tr_env, "sparknet") == 0) return true;
        return false;
    }

    bool init(
        int rank,
        int world_size,
        void* slab_ptr,
        size_t slab_bytes,
        const AllgatherFn& tcp_allgather,
        std::string& err_out
    ) {
        shutdown();
        if (world_size != kWorld || rank < 0 || rank >= kWorld) {
            err_out = "SparknetTransport requires world_size == 4";
            return false;
        }
        if (!slab_ptr || slab_bytes == 0u) {
            err_out = "SparknetTransport requires an allocated GpuDirectRing slab";
            return false;
        }
        const char* map_path = std::getenv("DS41_SPARKNET_MAP");
        if (!map_path || map_path[0] == '\0') {
            err_out = "DS41_SPARKNET_MAP is not set";
            return false;
        }
        int ring4_override = -1;
        if (const char* topo = std::getenv("DS41_SPARKNET_TOPOLOGY"); topo && topo[0] != '\0') {
            if (std::strcmp(topo, "ring4") == 0) ring4_override = 1;
            else if (std::strcmp(topo, "direct") == 0 || std::strcmp(topo, "switched") == 0) ring4_override = 0;
            else if (std::strcmp(topo, "mesh4") == 0) ring4_override = 2;
            else {
                err_out = std::string("invalid DS41_SPARKNET_TOPOLOGY: ") + topo;
                return false;
            }
        }
        if (!load_rank_config_from_json(map_path, rank, ring4_override, cfg_, err_out)) {
            return false;
        }
        if (cfg_.world != kWorld || cfg_.n_hca < 1) {
            err_out = "SparknetTransport requires 4 ranks and >=1 HCA";
            return false;
        }
        cfg_.traffic_class = resolve_sparknet_traffic_class_env(/*warn_on_invalid=*/true);
        log_links(map_path);

        host_slot_bytes_ = kDefaultHostSlotBytes;
        single_lane_max_bytes_ = 24576u;
        if (const char* esl = std::getenv("DS41_SPARKNET_SINGLE_LANE_MAX_BYTES"); esl && esl[0] != '\0') {
            const unsigned long long v = std::strtoull(esl, nullptr, 10);
            if (std::strspn(esl, "0123456789") == std::strlen(esl) && v <= 1048576ull) {
                single_lane_max_bytes_ = static_cast<uint32_t>(v);
            } else {
                std::fprintf(stderr, "[ds41_sparknet] rank=%d WARNING: DS41_SPARKNET_SINGLE_LANE_MAX_BYTES='%s' is not a number up to 1048576, using %u\n",
                             rank, esl, single_lane_max_bytes_);
            }
        }

        const char* hca_ptrs[SPARKNET_ROCE_MAX_LOCAL_HCAS] = {nullptr};
        for (int h = 0; h < cfg_.n_hca; ++h) {
            hca_ptrs[h] = cfg_.hca_names[static_cast<size_t>(h)].c_str();
        }

        // 0. Fail-closed cross-rank agreement on Sparknet wire parameters and slab layout.
        // This must stay the first exchange: the blob sizes below come from the linked sparknet library, and
        // ranks with different releases would wait for bytes that never come.
        {
            SparknetWireAgreement local_wire{};
            local_wire.ring4 = static_cast<int32_t>(cfg_.ring4);
            local_wire.n_stripes = static_cast<int32_t>(cfg_.n_stripes);
            local_wire.single_lane_max_bytes = single_lane_max_bytes_;
            local_wire.slab_bytes = static_cast<uint64_t>(slab_bytes);
            if (slab_bytes >= sizeof(ds41::comm::GpuDirectRingControl)) {
                local_wire.slab_layout_checksum =
                    reinterpret_cast<const ds41::comm::GpuDirectRingControl*>(slab_ptr)->layout_checksum;
            }
            local_wire.sparknet_version = DS41_SPARKNET_VERSION_NUMBER;
            local_wire.mesh_abi = static_cast<int32_t>(DS41_SPARKNET_MESH_ABI());
            local_wire.mesh_abi_header = DS41_SPARKNET_MESH_ABI_HEADER;
            local_wire.mesh_blob_bytes = static_cast<int32_t>(roce_mesh_blob_size());
            local_wire.host_abi = static_cast<int32_t>(DS41_SPARKNET_HOST_ABI());
            local_wire.host_abi_header = DS41_SPARKNET_HOST_ABI_HEADER;
            local_wire.host_blob_bytes = roce_blob_bytes();

            std::array<SparknetWireAgreement, kWorld> all_wire{};
            if (!tcp_allgather(&local_wire, all_wire.data(), sizeof(SparknetWireAgreement))) {
                err_out = "TCP allgather of sparknet wire agreement failed";
                return false;
            }
            // Fails with "sparknet cross-rank wire config mismatch vs rank N" on every rank.
            if (!check_sparknet_wire_agreement(local_wire, all_wire.data(), kWorld, err_out)) return false;
        }

        // Configure sparknet host-wake policy BEFORE creating/starting either the Direct-MR
        // mesh or host_ctx_ so ring4's relay thread (sparknet >= v0.9.0) cannot race with
        // init_host_wake_env() or park indefinitely on relay_parked.
        // host_ctx_ is driven strictly by roce_host_op() (which calls roce_wake_all()
        // on every collective), so event-driven futex parking stays enabled by default on
        // safe topologies/versions unless SPARKNET_ROCE_HOST_WAKE disables it.
        const HostWakePolicy host_wake_policy = apply_host_wake_policy(
            DS41_SPARKNET_VERSION_NUMBER, cfg_.ring4 == 1, std::getenv("SPARKNET_ROCE_HOST_WAKE"),
            [](int enable) { roce_set_host_wake(enable); },
            [rank](const HostWakePolicy&) {
                std::fprintf(stderr,
                    "[ds41_sparknet] rank=%d WARNING: built with sparknet %s on ring4; forcing host_wake=0 "
                    "before roce_mesh_create() to avoid the v0.9.x relay oversleep race (docs/switchless-ring.md)\n",
                    rank, DS41_SPARKNET_VERSION_STRING);
            });

        // 1. Initialize Direct-MR 4-node RoCE mesh on the caller's GpuDirectRing slab.
        const int mesh_blob_sz = roce_mesh_blob_size();
        std::vector<uint8_t> local_mesh_blob(static_cast<size_t>(mesh_blob_sz), 0u);
        std::vector<uint8_t> all_mesh_blobs(static_cast<size_t>(kWorld * mesh_blob_sz), 0u);
        char c_err[512] = {0};

        mesh_ = roce_mesh_create(
            rank, kWorld, cfg_.ring4,
            slab_ptr, slab_bytes,
            cfg_.n_hca, hca_ptrs, cfg_.gid_network.data(), cfg_.gid_prefix.data(),
            cfg_.n_stripes, cfg_.route_hca.data(), cfg_.traffic_class,
            local_mesh_blob.data(), c_err, sizeof(c_err));
        if (!mesh_) {
            err_out = std::string("roce_mesh_create failed: ") + c_err;
            shutdown();
            return false;
        }
        if (!tcp_allgather(local_mesh_blob.data(), all_mesh_blobs.data(), local_mesh_blob.size())) {
            err_out = "TCP allgather of sparknet mesh blobs failed";
            shutdown();
            return false;
        }
        if (roce_mesh_connect(mesh_, all_mesh_blobs.data(), all_mesh_blobs.size()) != 0) {
            err_out = std::string("roce_mesh_connect failed: ") + roce_mesh_error(mesh_);
            shutdown();
            return false;
        }
        if (roce_mesh_start(mesh_) != 0) {
            err_out = std::string("roce_mesh_start failed: ") + roce_mesh_error(mesh_);
            shutdown();
            return false;
        }
        if (host_wake_policy.forced_off_for_oversleep) {
            roce_set_host_wake(0);
        }
        ring_mesh_.bind(mesh_, rank, ds41::comm::kRingSlotRxBytes);

        // 2. Initialize isolated host-side collective context (Engram / argmax / small AG).
        uint64_t host_layout[7] = {0};
        if (roce_layout(kWorld, host_slot_bytes_, host_layout) != 0) {
            err_out = "roce_layout(host) failed";
            shutdown();
            return false;
        }
        host_recv_off_ = host_layout[0];
        host_send_off_ = host_layout[2];
        host_region_bytes_ = host_layout[4];
        if (::posix_memalign(&host_region_, 65536u, static_cast<size_t>(host_region_bytes_)) != 0 ||
            !host_region_) {
            err_out = "posix_memalign(host_region) failed";
            shutdown();
            return false;
        }
        std::memset(host_region_, 0, static_cast<size_t>(host_region_bytes_));
        auto* host_ctrl = reinterpret_cast<uint32_t*>(
            static_cast<uint8_t*>(host_region_) + host_layout[3]);
        host_ctrl[SPARKNET_ROCE_CTRL_TIMEOUT_WORD] = static_cast<uint32_t>(kDefaultTimeoutUs);

        const uint64_t host_blob_sz = roce_blob_bytes();
        std::vector<uint8_t> local_host_blob(static_cast<size_t>(host_blob_sz), 0u);
        std::vector<uint8_t> all_host_blobs(static_cast<size_t>(kWorld * host_blob_sz), 0u);
        c_err[0] = '\0';
        host_ctx_ = roce_create(
            kWorld, rank, hca_ptrs, cfg_.n_hca, cfg_.route_hca.data(), cfg_.n_stripes,
            cfg_.gid_network.data(), cfg_.gid_prefix.data(), cfg_.traffic_class, cfg_.ring4,
            host_region_, host_region_bytes_, host_slot_bytes_, c_err, sizeof(c_err));
        if (!host_ctx_) {
            err_out = std::string("roce_create(host) failed: ") + c_err;
            shutdown();
            return false;
        }
        if (roce_local_blob(host_ctx_, local_host_blob.data(), local_host_blob.size()) != 0 ||
            !tcp_allgather(local_host_blob.data(), all_host_blobs.data(), local_host_blob.size()) ||
            roce_connect(host_ctx_, all_host_blobs.data(), all_host_blobs.size()) != 0) {
            err_out = std::string("host roce_ctx bringup failed: ") + roce_error(host_ctx_);
            shutdown();
            return false;
        }
        if (roce_start(host_ctx_) != 0) {
            err_out = std::string("host roce_ctx bringup failed: ") + roce_error(host_ctx_);
            shutdown();
            return false;
        }
        if (host_wake_policy.forced_off_for_oversleep) {
            roce_set_host_wake(0);
        }

        host_seq_ = 0u;
        fault_logged_.store(false, std::memory_order_relaxed);
        active_.store(true, std::memory_order_release);
        return true;
    }

    void shutdown() noexcept {
        active_.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> lk(host_mu_);
        ring_mesh_.reset();
        if (mesh_) {
            roce_mesh_destroy(mesh_);
            mesh_ = nullptr;
        }
        if (host_ctx_) {
            roce_destroy(host_ctx_);
            host_ctx_ = nullptr;
        }
        if (host_region_) {
            std::free(host_region_);
            host_region_ = nullptr;
        }
    }

    // Fatal GPU-fault teardown: deactivate and retain mesh_ MR/QP over the retained
    // ring slab while still freeing host-only control/collective state.
    void abandon_mesh_on_gpu_fault() noexcept {
        active_.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> lk(host_mu_);
        ring_mesh_.reset();
        mesh_ = nullptr;
        if (host_ctx_) {
            roce_destroy(host_ctx_);
            host_ctx_ = nullptr;
        }
        if (host_region_) {
            std::free(host_region_);
            host_region_ = nullptr;
        }
    }

    bool active() const noexcept { return active_.load(std::memory_order_acquire); }
    bool healthy() const noexcept {
        if (!active_.load(std::memory_order_acquire) || !mesh_ || !host_ctx_) return false;
        if (roce_mesh_failed(mesh_) || roce_failed(host_ctx_)) {
            if (!fault_logged_.exchange(true, std::memory_order_acq_rel)) {
                std::fprintf(stderr,
                    "[ds41_sparknet] rank=%d UNHEALTHY mesh_failed=%d('%s') host_failed=%d('%s')\n",
                    cfg_.rank, roce_mesh_failed(mesh_), roce_mesh_error(mesh_),
                    roce_failed(host_ctx_), roce_error(host_ctx_));
            }
            return false;
        }
        return true;
    }
    bool host_healthy() const noexcept {
        return active_.load(std::memory_order_acquire) && host_ctx_ != nullptr && !roce_failed(host_ctx_);
    }
    bool ctrl_ready() const noexcept {
        return active_.load(std::memory_order_acquire) && mesh_ != nullptr && !roce_mesh_failed(mesh_);
    }
    int rank() const noexcept { return cfg_.rank; }
    int ring4() const noexcept { return cfg_.ring4; }
    int n_hca() const noexcept { return cfg_.n_hca; }
    int n_stripes() const noexcept { return cfg_.n_stripes; }
    int traffic_class() const noexcept { return cfg_.traffic_class; }
    size_t host_slot_bytes() const noexcept { return static_cast<size_t>(host_slot_bytes_); }
    uint64_t relay_cpu_observed() const noexcept {
        const uint64_t p1 = mesh_ ? roce_mesh_stat(mesh_, 3) : 0ull;
        return (p1 > 0ull) ? (p1 - 1ull) : 0ull;
    }

    ds41::comm::IRingTransport* ring_mesh() noexcept { return &ring_mesh_; }

    // RDMA control channel (rank 0 -> workers 1..3)
    bool post_ctrl_send(int peer_rank, const void* data, size_t nbytes, uint32_t seq) noexcept {
        return mesh_ != nullptr &&
               roce_mesh_post_ctrl_send(mesh_, peer_rank, data, nbytes, seq) == 0;
    }
    bool wait_ctrl_send(int peer_rank, uint32_t seq, int timeout_ms) noexcept {
        return mesh_ != nullptr &&
               roce_mesh_wait_ctrl_send(mesh_, peer_rank, seq, timeout_ms) == 0;
    }
    int try_poll_ctrl_recv(uint32_t expected_seq, const uint8_t** data_out, size_t* len_out) noexcept {
        if (!mesh_) return -1;
        return roce_mesh_try_poll_ctrl_recv(mesh_, expected_seq, data_out, len_out);
    }

    // ========================================================================
    // Host-Side Collectives (isolated host_ctx_, thread-safe via host_mu_)
    // ========================================================================

    void set_host_allgather_timeout_us(uint64_t us) noexcept { host_allgather_timeout_us_ = us; }

    bool host_allgather_bytes(
        const void* local_in,
        void* out_all,
        size_t bytes_per_rank,
        bool allow_mesh_fault = false
    ) {
        if (bytes_per_rank == 0u) return true;
        if (!local_in || !out_all) return false;
        std::lock_guard<std::mutex> lk(host_mu_);
        if (!(allow_mesh_fault ? host_healthy() : healthy())) return false;
        auto* dst = static_cast<uint8_t*>(out_all);
        std::memcpy(dst + static_cast<size_t>(cfg_.rank) * bytes_per_rank, local_in, bytes_per_rank);

        const size_t max_chunk = static_cast<size_t>(host_slot_bytes_) & ~15ull;
        const auto* src = static_cast<const uint8_t*>(local_in);
        for (size_t off = 0u; off < bytes_per_rank; off += max_chunk) {
            const uint32_t cnt = static_cast<uint32_t>(std::min(max_chunk, bytes_per_rank - off));
            const uint32_t wire = (cnt + 15u) & ~15u;
            const uint32_t seq = ++host_seq_;
            const uint32_t slot = seq & 1u;
            uint8_t* send = static_cast<uint8_t*>(host_region_) + host_send_off_ +
                            static_cast<size_t>(slot) * host_slot_bytes_;
            std::memcpy(send, src + off, cnt);
            if (wire > cnt) std::memset(send + cnt, 0, wire - cnt);
            const uint32_t raw = wire | ((wire <= single_lane_max_bytes_) ? SPARKNET_ROCE_MODE_SINGLE_LANE : 0u);
            if (roce_host_op(host_ctx_, seq, raw, host_allgather_timeout_us_) != 0) return false;
            for (int p = 0; p < kWorld; ++p) {
                if (p == cfg_.rank) continue;
                const uint8_t* rx = static_cast<const uint8_t*>(host_region_) + host_recv_off_ +
                    (static_cast<size_t>(p) * SPARKNET_ROCE_SLOTS + slot) * host_slot_bytes_;
                std::memcpy(dst + static_cast<size_t>(p) * bytes_per_rank + off, rx, cnt);
            }
        }
        return true;
    }

    bool host_allreduce_argmax(
        ds41::runtime::DistributedArgmaxCandidate* cands,
        int M,
        bool enforce_shards = false
    ) {
        if (M <= 0) return true;
        const size_t nbytes = static_cast<size_t>(M) * sizeof(ds41::runtime::DistributedArgmaxCandidate);
        ds41::runtime::DistributedArgmaxCandidate stack_all[kWorld * 64];
        std::vector<ds41::runtime::DistributedArgmaxCandidate> heap_all;
        ds41::runtime::DistributedArgmaxCandidate* all = stack_all;
        if (M > 64) {
            heap_all.resize(static_cast<size_t>(kWorld * M));
            all = heap_all.data();
        }
        if (!host_allgather_bytes(cands, all, nbytes)) return false;
        const auto bounds_for = [&](int r) noexcept -> ds41::tp::Range {
            return enforce_shards ? ds41::tp::vocab_range(r, kWorld) : ds41::tp::Range{0, 0};
        };
        const ds41::tp::Range r0_rng = bounds_for(0);
        for (int m = 0; m < M; ++m) {
            auto best = ds41::numeric_guard::sanitize_argmax_cand(
                all[static_cast<size_t>(m)],
                static_cast<int32_t>(r0_rng.begin()),
                static_cast<int32_t>(r0_rng.end()));
            for (int r = 1; r < kWorld; ++r) {
                const ds41::tp::Range rr = bounds_for(r);
                const auto cand = ds41::numeric_guard::sanitize_argmax_cand(
                    all[static_cast<size_t>(r * M + m)],
                    static_cast<int32_t>(rr.begin()),
                    static_cast<int32_t>(rr.end()));
                best = ds41::numeric_guard::merge_argmax_cand(best, cand);
            }
            cands[m] = best;
        }
        return true;
    }

    bool host_gather_disjoint_bf16(__nv_bfloat16* h_buf, size_t num_elems) {
        if (num_elems == 0u) return true;
        if (!h_buf) return false;
        std::lock_guard<std::mutex> lk(host_mu_);
        if (!healthy()) return false;
        auto* u16 = reinterpret_cast<uint16_t*>(h_buf);
        const size_t max_elems = (static_cast<size_t>(host_slot_bytes_) / sizeof(uint16_t)) & ~7ull;
        for (size_t off = 0u; off < num_elems; off += max_elems) {
            const size_t cnt = std::min(max_elems, num_elems - off);
            const uint32_t nbytes = static_cast<uint32_t>(cnt * sizeof(uint16_t));
            const uint32_t wire = (nbytes + 15u) & ~15u;
            const uint32_t seq = ++host_seq_;
            const uint32_t slot = seq & 1u;
            uint8_t* send = static_cast<uint8_t*>(host_region_) + host_send_off_ +
                            static_cast<size_t>(slot) * host_slot_bytes_;
            std::memcpy(send, u16 + off, nbytes);
            if (wire > nbytes) std::memset(send + nbytes, 0, wire - nbytes);
            const uint32_t raw = wire | ((wire <= single_lane_max_bytes_) ? SPARKNET_ROCE_MODE_SINGLE_LANE : 0u);
            if (roce_host_op(host_ctx_, seq, raw, kDefaultTimeoutUs) != 0) return false;
            for (int p = 0; p < kWorld; ++p) {
                if (p == cfg_.rank) continue;
                const auto* rx = reinterpret_cast<const uint16_t*>(
                    static_cast<const uint8_t*>(host_region_) + host_recv_off_ +
                    (static_cast<size_t>(p) * SPARKNET_ROCE_SLOTS + slot) * host_slot_bytes_);
                for (size_t i = 0u; i < cnt; ++i) {
                    u16[off + i] |= rx[i];
                }
            }
        }
        return true;
    }

    bool host_reducescatter_disjoint_bf16(__nv_bfloat16* h_buf, size_t total_elems) {
        if (total_elems == 0u) return true;
        if (!h_buf || (total_elems % 4u) != 0u) return false;
        std::lock_guard<std::mutex> lk(host_mu_);
        if (!healthy()) return false;
        auto* u16 = reinterpret_cast<uint16_t*>(h_buf);
        const size_t q_elems = total_elems / 4u;
        const size_t max_q_elems = ((static_cast<size_t>(host_slot_bytes_) / 4u) / sizeof(uint16_t)) & ~7ull;
        for (size_t off = 0u; off < q_elems; off += max_q_elems) {
            const size_t cnt = std::min(max_q_elems, q_elems - off);
            const uint32_t chunk_bytes = static_cast<uint32_t>(cnt * sizeof(uint16_t));
            const uint32_t wire = (chunk_bytes + 15u) & ~15u;
            const uint32_t seq = ++host_seq_;
            const uint32_t slot = seq & 1u;
            uint8_t* send = static_cast<uint8_t*>(host_region_) + host_send_off_ +
                            static_cast<size_t>(slot) * host_slot_bytes_;
            for (int p = 0; p < kWorld; ++p) {
                if (p == cfg_.rank) continue;
                uint8_t* dst_p = send + static_cast<size_t>(p) * wire;
                std::memcpy(dst_p, u16 + static_cast<size_t>(p) * q_elems + off, chunk_bytes);
                if (wire > chunk_bytes) std::memset(dst_p + chunk_bytes, 0, wire - chunk_bytes);
            }
            const uint32_t raw = wire | SPARKNET_ROCE_MODE_EXCHANGE |
                                 ((wire <= single_lane_max_bytes_) ? SPARKNET_ROCE_MODE_SINGLE_LANE : 0u);
            if (roce_host_op(host_ctx_, seq, raw, kDefaultTimeoutUs) != 0) return false;
            uint16_t* own_dst = u16 + static_cast<size_t>(cfg_.rank) * q_elems + off;
            for (int p = 0; p < kWorld; ++p) {
                if (p == cfg_.rank) continue;
                const auto* rx = reinterpret_cast<const uint16_t*>(
                    static_cast<const uint8_t*>(host_region_) + host_recv_off_ +
                    (static_cast<size_t>(p) * SPARKNET_ROCE_SLOTS + slot) * host_slot_bytes_);
                for (size_t i = 0u; i < cnt; ++i) {
                    own_dst[i] |= rx[i];
                }
            }
        }
        return true;
    }

    template <typename OnRxFn>
    bool host_exchange_engram_sparse_a2a_268b(
        const std::array<std::vector<uint8_t>, 4>& tx_by_dst,
        size_t max_rx_entries_per_peer,
        OnRxFn&& on_rx_entries,
        size_t* out_total_rx_entries
    ) {
        if (out_total_rx_entries) *out_total_rx_entries = 0u;
        constexpr size_t kEntryBytes = 268u;
        std::lock_guard<std::mutex> lk(host_mu_);
        if (!healthy()) return false;

        uint64_t all_tx[4][4] = {{0}};
        for (int p = 0; p < kWorld; ++p) {
            if (p == cfg_.rank) continue;
            if ((tx_by_dst[static_cast<size_t>(p)].size() % kEntryBytes) != 0u) return false;
            all_tx[cfg_.rank][p] = tx_by_dst[static_cast<size_t>(p)].size() / kEntryBytes;
        }
        {
            const uint32_t seq = ++host_seq_;
            const uint32_t slot = seq & 1u;
            uint8_t* send = static_cast<uint8_t*>(host_region_) + host_send_off_ +
                            static_cast<size_t>(slot) * host_slot_bytes_;
            std::memcpy(send, all_tx[cfg_.rank], sizeof(all_tx[cfg_.rank]));
            if (roce_host_op(host_ctx_, seq, 32u | SPARKNET_ROCE_MODE_SINGLE_LANE, kDefaultTimeoutUs) != 0) {
                return false;
            }
            for (int p = 0; p < kWorld; ++p) {
                if (p == cfg_.rank) continue;
                const uint8_t* rx = static_cast<const uint8_t*>(host_region_) + host_recv_off_ +
                    (static_cast<size_t>(p) * SPARKNET_ROCE_SLOTS + slot) * host_slot_bytes_;
                std::memcpy(all_tx[p], rx, sizeof(all_tx[p]));
            }
        }
        uint64_t rx_counts[4] = {0, 0, 0, 0};
        uint64_t global_max = 0ull;
        for (int r = 0; r < kWorld; ++r) {
            for (int q = 0; q < kWorld; ++q) {
                if (r == q) continue;
                if (all_tx[r][q] > global_max) global_max = all_tx[r][q];
            }
        }
        for (int p = 0; p < kWorld; ++p) {
            if (p == cfg_.rank) continue;
            rx_counts[p] = all_tx[p][cfg_.rank];
            if (rx_counts[p] > static_cast<uint64_t>(max_rx_entries_per_peer)) return false;
        }
        if (global_max == 0ull) return true;
        const uint64_t (&tx_counts)[4] = all_tx[cfg_.rank];

        const size_t max_chunk_bytes = static_cast<size_t>(host_slot_bytes_ / 4u) & ~15ull;
        const size_t max_chunk_entries = max_chunk_bytes / kEntryBytes;
        if (max_chunk_entries == 0u) return false;

        size_t total_rx = 0u;
        for (uint64_t off_e = 0ull; off_e < global_max; off_e += static_cast<uint64_t>(max_chunk_entries)) {
            const size_t chunk_e = static_cast<size_t>(
                std::min<uint64_t>(static_cast<uint64_t>(max_chunk_entries), global_max - off_e));
            const uint32_t chunk_bytes = static_cast<uint32_t>(chunk_e * kEntryBytes);
            const uint32_t wire = (chunk_bytes + 15u) & ~15u;
            const uint32_t seq = ++host_seq_;
            const uint32_t slot = seq & 1u;
            uint8_t* send = static_cast<uint8_t*>(host_region_) + host_send_off_ +
                            static_cast<size_t>(slot) * host_slot_bytes_;
            for (int p = 0; p < kWorld; ++p) {
                if (p == cfg_.rank) continue;
                uint8_t* p_send = send + static_cast<size_t>(p) * wire;
                const size_t valid_tx = (off_e < tx_counts[p])
                    ? static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(chunk_e), tx_counts[p] - off_e))
                    : 0u;
                const size_t valid_bytes = valid_tx * kEntryBytes;
                if (valid_bytes > 0u) {
                    std::memcpy(p_send,
                                tx_by_dst[static_cast<size_t>(p)].data() + static_cast<size_t>(off_e) * kEntryBytes,
                                valid_bytes);
                }
                if (valid_bytes < wire) {
                    std::memset(p_send + valid_bytes, 0, wire - valid_bytes);
                }
            }
            const uint32_t raw = wire | SPARKNET_ROCE_MODE_EXCHANGE |
                                 ((wire <= single_lane_max_bytes_) ? SPARKNET_ROCE_MODE_SINGLE_LANE : 0u);
            if (roce_host_op(host_ctx_, seq, raw, kDefaultTimeoutUs) != 0) return false;
            for (int p = 0; p < kWorld; ++p) {
                if (p == cfg_.rank) continue;
                const size_t valid_rx = (off_e < rx_counts[p])
                    ? static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(chunk_e), rx_counts[p] - off_e))
                    : 0u;
                if (valid_rx > 0u) {
                    const uint8_t* rx = static_cast<const uint8_t*>(host_region_) + host_recv_off_ +
                        (static_cast<size_t>(p) * SPARKNET_ROCE_SLOTS + slot) * host_slot_bytes_;
                    if (!on_rx_entries(rx, valid_rx)) return false;
                    total_rx += valid_rx;
                }
            }
        }
        if (out_total_rx_entries) *out_total_rx_entries = total_rx;
        return true;
    }

    template <typename ScatterFn>
    bool host_allgather_compact_268b(
        const uint8_t* local_entries_268b,
        size_t local_count,
        size_t total_expected_rows,
        ScatterFn&& scatter_entries
    ) {
        if (total_expected_rows == 0u) return true;
        constexpr size_t kEntryBytes = 268u;
        std::lock_guard<std::mutex> lk(host_mu_);
        if (!healthy()) return false;

        uint64_t all_counts[4] = {0, 0, 0, 0};
        all_counts[cfg_.rank] = static_cast<uint64_t>(local_count);
        {
            const uint32_t seq = ++host_seq_;
            const uint32_t slot = seq & 1u;
            uint8_t* send = static_cast<uint8_t*>(host_region_) + host_send_off_ +
                            static_cast<size_t>(slot) * host_slot_bytes_;
            uint64_t hdr[2] = {static_cast<uint64_t>(local_count), 0ull};
            std::memcpy(send, hdr, 16u);
            if (roce_host_op(host_ctx_, seq, 16u | SPARKNET_ROCE_MODE_SINGLE_LANE, kDefaultTimeoutUs) != 0) {
                return false;
            }
            for (int p = 0; p < kWorld; ++p) {
                if (p == cfg_.rank) continue;
                const uint8_t* rx = static_cast<const uint8_t*>(host_region_) + host_recv_off_ +
                    (static_cast<size_t>(p) * SPARKNET_ROCE_SLOTS + slot) * host_slot_bytes_;
                std::memcpy(&all_counts[p], rx, sizeof(uint64_t));
            }
        }
        uint64_t sum_cnt = 0ull, max_cnt = 0ull;
        for (int r = 0; r < kWorld; ++r) {
            sum_cnt += all_counts[r];
            max_cnt = std::max(max_cnt, all_counts[r]);
        }
        if (sum_cnt != static_cast<uint64_t>(total_expected_rows)) return false;
        if (local_count > 0u && !scatter_entries(local_entries_268b, local_count)) return false;
        if (max_cnt == 0ull) return true;

        const size_t max_chunk_entries = (static_cast<size_t>(host_slot_bytes_) & ~15ull) / kEntryBytes;
        for (uint64_t off_e = 0ull; off_e < max_cnt; off_e += static_cast<uint64_t>(max_chunk_entries)) {
            const size_t chunk_e = static_cast<size_t>(
                std::min<uint64_t>(static_cast<uint64_t>(max_chunk_entries), max_cnt - off_e));
            const uint32_t chunk_bytes = static_cast<uint32_t>(chunk_e * kEntryBytes);
            const uint32_t wire = (chunk_bytes + 15u) & ~15u;
            const uint32_t seq = ++host_seq_;
            const uint32_t slot = seq & 1u;
            uint8_t* send = static_cast<uint8_t*>(host_region_) + host_send_off_ +
                            static_cast<size_t>(slot) * host_slot_bytes_;
            const size_t valid_tx = (off_e < static_cast<uint64_t>(local_count))
                ? static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(chunk_e),
                                                         static_cast<uint64_t>(local_count) - off_e))
                : 0u;
            if (valid_tx > 0u) {
                std::memcpy(send, local_entries_268b + static_cast<size_t>(off_e) * kEntryBytes,
                            valid_tx * kEntryBytes);
            }
            if (valid_tx * kEntryBytes < wire) {
                std::memset(send + valid_tx * kEntryBytes, 0, wire - valid_tx * kEntryBytes);
            }
            const uint32_t raw = wire | ((wire <= single_lane_max_bytes_) ? SPARKNET_ROCE_MODE_SINGLE_LANE : 0u);
            if (roce_host_op(host_ctx_, seq, raw, kDefaultTimeoutUs) != 0) return false;
            for (int p = 0; p < kWorld; ++p) {
                if (p == cfg_.rank) continue;
                const size_t valid_rx = (off_e < all_counts[p])
                    ? static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(chunk_e),
                                                             all_counts[p] - off_e))
                    : 0u;
                if (valid_rx > 0u) {
                    const uint8_t* rx = static_cast<const uint8_t*>(host_region_) + host_recv_off_ +
                        (static_cast<size_t>(p) * SPARKNET_ROCE_SLOTS + slot) * host_slot_bytes_;
                    if (!scatter_entries(rx, valid_rx)) return false;
                }
            }
        }
        return true;
    }

private:
    // One line per cable, and a warning for everything that costs bandwidth or cannot connect.
    void log_links(const char* map_path) const {
        std::array<HcaLinkInfo, kSparknetMaxLocalHcas> info{};
        for (int h = 0; h < cfg_.n_hca; ++h) {
            info[static_cast<size_t>(h)] =
                read_hca_link_info("/sys/class/infiniband", cfg_.hca_names[static_cast<size_t>(h)]);
        }
        LinkReport rep = describe_links(cfg_, info);
        if (cfg_.ring4 == 1) {
            std::ifstream ifs(map_path);
            std::ostringstream text;
            text << ifs.rdbuf();
            for (auto& w : ring_map_warnings(text.str())) rep.warnings.push_back(std::move(w));
        }
        for (const auto& l : rep.lines) {
            std::fprintf(stderr, "[ds41_sparknet] rank=%d %s\n", cfg_.rank, l.c_str());
        }
        for (const auto& w : rep.warnings) {
            std::fprintf(stderr, "[ds41_sparknet] rank=%d WARNING: %s\n", cfg_.rank, w.c_str());
        }
    }

    SparknetRankConfig cfg_{};
    std::atomic<bool> active_{false};
    mutable std::atomic<bool> fault_logged_{false};

    roce_mesh_t* mesh_ = nullptr;
    SparknetRingMesh ring_mesh_{};

    roce_ctx_t* host_ctx_ = nullptr;
    void* host_region_ = nullptr;
    uint64_t host_region_bytes_ = 0u;
    uint64_t host_slot_bytes_ = kDefaultHostSlotBytes;
    uint64_t host_recv_off_ = 0u;
    uint64_t host_send_off_ = 0u;
    uint32_t single_lane_max_bytes_ = 24576u;
    uint32_t host_seq_ = 0u;
    uint64_t host_allgather_timeout_us_ = kDefaultTimeoutUs;
    std::mutex host_mu_{};
};

} // namespace ds41::sparknet_bridge

#endif // DS41_HAS_SPARKNET
