// DS41_TP3_VISION_ROCE: image features from rank 0 to ranks 1 and 2 over the triangle, one hop each, instead of
// management TCP. Runs shipped code on three ring proxies: ClusterMesh::ring_bcast_root0_bytes, the gate around
// it and its kernels are cut out of the CUDA sources (tests/extract_methods.py). Only the kernels that need a
// whole warp, the two waits, are written again here.

#include "ring3_fabric.hpp"

#include "ds41_startup_agree.hpp"
#include "ds41_tp3_moe_2wave.hpp"
#include "ds41_tp_policy.hpp"
#include "ds41_vision_roce_bcast.hpp"

#include <algorithm>
#include <limits>
#include <string>

using namespace ring3_test;
namespace vr = ds41::vision_roce;

// --- A CUDA launch on the host: every thread of the grid, one after the other. None of the kernels here has a
// barrier on the path with a GpuRingDevState.
namespace {

using cudaStream_t = int;
constexpr int cudaSuccess = 0;
int cudaGetLastError() { return 0; }

struct Dim { unsigned x; };
thread_local Dim gridDim{}, blockDim{}, blockIdx{}, threadIdx{};
thread_local cudaStream_t launch_stream = -1;
void launch(size_t grid, size_t block, size_t, cudaStream_t stream) {
    gridDim.x = unsigned(grid);
    blockDim.x = unsigned(block);
    launch_stream = stream;
}
template <class F>
void every_thread(F&& f) {
    for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x) {
        for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x) f();
    }
}

struct uint4 { uint32_t x, y, z, w; };
template <class T> T __ldcv(const T* p) { return *p; }
template <class T> void __stcg(T* p, T v) { *p = v; }
void __syncthreads() { CHECK(false, "a barrier needs all threads at once"); }
void __threadfence_system() { std::atomic_thread_fence(std::memory_order_seq_cst); }

int wait_timeout_ms = 1500; // ring_host_spin_until counts spins in 32 bits, which a fast host uses up in 4 s
std::atomic<int> root_releases{0};

} // namespace

#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static thread_local
#define __restrict__ __restrict

namespace ds41::comm {
inline uint32_t ds41_ring_load_fault_device(GpuDirectRingControl* c) { return ring_host_load_acquire_u32(&c->fault); }
inline uint32_t ds41_ring_latch_fault_sys_u32(uint32_t* p, uint32_t code) { return ring_host_latch_fault_release_u32(p, code); }
inline void ds41_st_rel_sys_u64(uint64_t* p, uint64_t v) { ring_host_store_release(p, v); }
inline bool ds41_ring_wait_send_credit_device(GpuDirectRingControl*, GpuDirectRingSlot*, uint64_t) {
    CHECK(false, "the staging kernel must not wait: the engine has a kernel for that");
    return false;
}
} // namespace ds41::comm

namespace device { // the kernels as they ship, for one thread
using namespace ds41::comm;
#include "tp3_vision_ring_kernels.inc"
#include "tp3_vision_rx_kernels.inc"
} // namespace device

namespace ds41::comm { // the same names as the engine launches
template <class... A> void ds41_ring_stage_tx_bytes_kernel(A... a) {
    every_thread([&] { device::ds41_ring_stage_tx_bytes_kernel(a...); });
}
template <class... A> void ds41_ring_signal_ready_kernel(A... a) {
    every_thread([&] { device::ds41_ring_signal_ready_kernel(a...); });
}
template <int W, class... A> void ds41_ring_unpack_bcast_root0_bytes_kernel(A... a) {
    every_thread([&] { device::ds41_ring_unpack_bcast_root0_bytes_kernel<W>(a...); });
}
template <int W, class... A> void ds41_ring_root_release_kernel(A... a) {
    ++root_releases;
    every_thread([&] { device::ds41_ring_root_release_kernel<W>(a...); });
}
// Written again: one warp polls. Same reads and the same results as the kernels.
inline void ds41_ring_wait_send_credit_1thread_kernel(GpuDirectRingControl* ctrl, GpuRingDevState* ds) {
    CHECK(gridDim.x == 1 && blockDim.x == 32, "one warp");
    if (ds->fault_cached != 0u) return;
    const uint64_t next = ds->gpu_seq_counter + 1u;
    const GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next, ds->initial_seq)];
    const bool need = next - ds->initial_seq > kGpuDirectRingSlots;
    const bool ok = ring_host_spin_until(ctrl, uint32_t(wait_timeout_ms), [&] {
        return !need || ring_seq_reached(ring_host_load_acquire(&slot.send_done_seq), next - kGpuDirectRingSlots);
    });
    if (!ok) ds->fault_cached = 1u;
}
template <int W>
void ds41_ring_wait_one_peer_kernel(GpuDirectRingControl* ctrl, uint64_t bytes, int k, uint32_t, uint64_t lag,
                                    GpuRingDevState* ds) {
    CHECK(gridDim.x == 1 && blockDim.x == 32 && lag == 0u, "one warp, the newest op");
    if (ds->fault_cached != 0u) return;
    const uint64_t seq = ds->gpu_seq_counter;
    const uint32_t s = ring_slot_index(seq, ds->initial_seq);
    GpuDirectRingSlot& slot = ctrl->slots[s];
    device::ds41_ring_release_prev_slot<W>(ctrl, &slot, seq);
    const bool dual = ring_use_dual_rail(size_t(bytes), ds->slot_flags[s], ds->rsbal_enabled != 0u, size_t(ds->rsbal_min_bytes));
    const bool ok = ring_host_spin_until(ctrl, uint32_t(wait_timeout_ms), [&] {
        return ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[k][0].seq), seq) &&
               (!dual || ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[k][1].seq), seq));
    });
    if (!ok) ds->fault_cached = 1u;
}
} // namespace ds41::comm
namespace ds41::vision_roce {
template <class... A> void ds41_vision_rx_begin_kernel(A... a) {
    every_thread([&] { device::ds41_vision_rx_begin_kernel(a...); });
}
template <class... A> void ds41_vision_rx_commit_kernel(A... a) {
    every_thread([&] { device::ds41_vision_rx_commit_kernel(a...); });
}
} // namespace ds41::vision_roce

namespace {

constexpr size_t kRow = vr::kVisionRowBytesBf16;
constexpr cudaStream_t kStream = 7;

// What the cut methods use of ClusterMesh.
struct Mesh {
    struct Slab {
        GpuDirectRingControl* ctrl = nullptr;
        GpuRingDevState* ds = nullptr;
        bool is_allocated() const { return ctrl != nullptr; }
        GpuDirectRingControl* control_host() const { return ctrl; }
        GpuDirectRingControl* control_dev() const { return ctrl; }
        GpuRingDevState* dev_state() const { return ds; }
    } ring_alloc_;
    struct Proxy {
        bool direct = true;
        bool direct_mr_active() const { return direct; }
    } ring_proxy_;
    int world_size_ = 3, rank_ = 0;
    std::atomic<bool> poisoned_{false};
    bool ring_direct_ = true, rsbal_enabled_ = true, ring4_ = false;
    bool vision_roce_bcast_requested_ = true, ring4_vision_roce_requested_ = false, vision_roce_bcast_enabled_ = true;
    ds41::tp::TpFeaturePolicy tp_policy_ = ds41::tp::tp_feature_policy(3);
    size_t roce_chunk_bytes_ = 0, kRingSlotTxBytes = 0, kRingSlotRxBytes = 0;
    int pending_streams = 0;

    bool ring_direct_active() const { return ring_direct_; }
    bool sparknet_ring4() const { return ring4_; }
    void quiesce_and_poison_ring() { poisoned_ = true; }
    void record_ring_pending_stream(cudaStream_t s) {
        CHECK(s == kStream && launch_stream == kStream, "all launches belong to the caller's stream");
        ++pending_streams;
    }
#include "tp3_vision_mesh_methods.inc"
};

struct Rig {
    Cluster3 c;
    std::array<GpuRingDevState, 3> ds{};
    std::array<Mesh, 3> mesh;
    size_t slot;

    explicit Rig(size_t slot_bytes, uint64_t initial_seq = 0, bool rsbal = true, bool shared_port = false)
        : c(true, slot_bytes, slot_bytes, 1u << 16, initial_seq, 65536, shared_port), slot(slot_bytes) {
        for (int r = 0; r < 3; ++r) {
            GpuDirectRingControl* ctrl = c.ctrl(r);
            ctrl->rsbal_enabled = rsbal;
            GpuRingDevState& d = ds[size_t(r)];
            d.gpu_seq_counter = d.initial_seq = initial_seq;
            d.self_rank = uint32_t(r);
            d.direct_mr_enabled = 1u;
            d.rsbal_enabled = rsbal;
            d.rsbal_min_bytes = ctrl->rsbal_min_bytes;
            for (uint32_t s = 0; s < kGpuDirectRingSlots; ++s) {
                d.tx_buf[s] = ctrl->slots[s].tx_buf;
                for (int k = 0; k < 2; ++k) d.rx_buf[s][k] = ctrl->slots[s].rx_buf[k];
            }
            Mesh& m = mesh[size_t(r)];
            m.ring_alloc_ = {ctrl, &d};
            m.rank_ = r;
            m.rsbal_enabled_ = rsbal;
            m.roce_chunk_bytes_ = m.kRingSlotTxBytes = m.kRingSlotRxBytes = slot_bytes;
        }
    }
    // The GPU half of any other op: signal, wait for all peers (which releases the op before), read.
    void other_op(int r, GpuDirectRingOp op, size_t elems, uint32_t dtype, const std::function<void(uint8_t*)>& fill,
                  const std::function<void(const GpuDirectRingSlot&)>& read) {
        GpuDirectRingControl* ctrl = c.ctrl(r);
        GpuRingDevState& d = ds[size_t(r)];
        launch(1, 32, 0, kStream), ds41_ring_wait_send_credit_1thread_kernel(ctrl, &d);
        CHECK(d.fault_cached == 0u, "rank %d has no send credit, fault %u", r, ctrl->fault);
        fill(c.next_slot(r).tx_buf);
        launch(1, 1, 0, kStream), ds41_ring_signal_ready_kernel(ctrl, op, uint64_t(elems), dtype, uint32_t(kRingFlagRsbalDualRail), &d);
        const uint64_t seq = d.gpu_seq_counter;
        GpuDirectRingSlot& slot_ref = ctrl->slots[ring_slot_index(seq, d.initial_seq)];
        device::ds41_ring_release_prev_slot<3>(ctrl, &slot_ref, seq);
        CHECK(ring_host_wait_slot(ctrl, seq), "rank %d op %u fault %u", r, unsigned(op), ctrl->fault);
        read(slot_ref);
    }
    void allreduce(int r, size_t n, uint64_t seed) {
        other_op(r, GpuDirectRingOp::ALLREDUCE_F32_1HOP, n, 4,
                 [&](uint8_t* tx) { for (size_t i = 0; i < n; ++i) reinterpret_cast<float*>(tx)[i] = value(seed, r, i); },
                 [&](const GpuDirectRingSlot& s) {
                     std::vector<float> out(n);
                     ring_host_reduce4_f32(s, r, out.data(), nullptr, n);
                     for (size_t i = 0; i < n; ++i) CHECK(bits(out[i]) == bits(ref_sum(seed, i)), "sum rank %d i %zu", r, i);
                 });
    }
    // DS41_TP3_MOE_2WAVE_AR next to it: both waves of one op.
    void two_waves(int r, int M, uint64_t seed) {
        namespace tw = ds41::tp3_moe_2wave;
        GpuDirectRingControl* ctrl = c.ctrl(r);
        const size_t n = size_t(M) * tw::kHidden;
        uint64_t seq = 0;
        GpuDirectRingSlot* const slot_ptr = tw::host_begin(ctrl, M, kRingFlagRsbalDualRail, &seq);
        CHECK(slot_ptr != nullptr, "begin");
        GpuDirectRingSlot& s = *slot_ptr;
        for (size_t i = 0; i < n; ++i) reinterpret_cast<float*>(s.tx_buf)[i] = value(seed, r, i);
        ds[size_t(r)].gpu_seq_counter = seq;
        device::ds41_ring_release_prev_slot<3>(ctrl, &s, seq);
        for (int w = 0; w < tw::kWaves; ++w) tw::host_ring_wave(s, w, seq);
        CHECK(ring_host_wait_slot(ctrl, seq), "two waves rank %d fault %u", r, ctrl->fault);
        const auto* own = reinterpret_cast<const float*>(s.tx_buf);
        const auto* nxt = reinterpret_cast<const float*>(s.rx_buf[ring_peer_index(r, (r + 1) % 3, 3)]);
        const auto* prv = reinterpret_cast<const float*>(s.rx_buf[ring_peer_index(r, (r + 2) % 3, 3)]);
        for (size_t i = 0; i < n; ++i) {
            const float* by_rank[3]{};
            by_rank[r] = own + i;
            by_rank[(r + 1) % 3] = nxt + i;
            by_rank[(r + 2) % 3] = prv + i;
            const float sum = (*by_rank[0] + *by_rank[1]) + *by_rank[2];
            CHECK(bits(sum) == bits(ref_sum(seed, i)), "two waves rank %d i %zu", r, i);
        }
    }
};

struct Result {
    std::array<std::vector<uint8_t>, 3> rx;
    std::array<ds41::vision::VisionRxCompletion, 3> comp{};
    std::array<bool, 3> ok{};
};

constexpr uint8_t kOld = 0xA5; // what the slab held before
constexpr size_t kGuard = 64;

// One broadcast as the engine does it. `shift` moves source and target off their alignment.
Result broadcast(Rig& g, const std::vector<uint8_t>& img, size_t cap, uint32_t vseq, size_t shift = 0) {
    Result out;
    std::vector<uint8_t> src(img.size() + shift + 16);
    uint8_t* const s = src.data() + (16 - reinterpret_cast<uintptr_t>(src.data()) % 16) % 16 + shift;
    std::memcpy(s, img.data(), img.size());
    on_ranks([&](int r) {
        Mesh& m = g.mesh[size_t(r)];
        std::vector<uint8_t> dst(img.size() + 2 * kGuard + shift, kOld);
        if (r == 0) {
            out.ok[0] = m.ring_bcast_root0_bytes(s, nullptr, img.size(), cap, kStream, vseq, nullptr);
            return;
        }
        out.ok[size_t(r)] = m.ring_bcast_root0_bytes(nullptr, dst.data() + kGuard + shift, img.size(), cap, kStream, vseq,
                                                     &out.comp[size_t(r)]);
        for (size_t i = 0; i < kGuard + shift; ++i) CHECK(dst[i] == kOld, "wrote before the slab");
        for (size_t i = 0; i < kGuard; ++i) CHECK(dst[dst.size() - 1 - i] == kOld, "wrote behind the slab");
        out.rx[size_t(r)].assign(dst.begin() + long(kGuard + shift), dst.begin() + long(kGuard + shift + img.size()));
    });
    return out;
}

std::vector<uint8_t> image(uint64_t seed, size_t bytes) {
    std::vector<uint8_t> v(bytes);
    for (size_t i = 0; i < bytes; ++i) v[i] = byte_value(seed, 0, 3, i);
    return v;
}

bool completed(const Result& res, int r, uint32_t vseq) {
    return ds41::vision::vision_rx_completion_valid(res.comp[size_t(r)], vseq);
}

void check_exact(const Result& res, const std::vector<uint8_t>& img, uint32_t vseq) {
    for (int r = 0; r < 3; ++r) CHECK(res.ok[size_t(r)], "rank %d failed", r);
    for (int r = 1; r < 3; ++r) {
        CHECK(completed(res, r, vseq), "rank %d has no completion", r);
        CHECK(res.rx[size_t(r)] == img, "rank %d got other bytes, %zu in all", r, img.size());
    }
}

// The guarded injection of the runtime: exact rows or nothing at all.
void check_injection(const Result& res, int r, const std::vector<uint8_t>& img, uint32_t vseq, bool want) {
    constexpr int kH = int(ds41::kHiddenSize);
    const int rows = int(img.size() / kRow);
    std::vector<uint32_t> idx(static_cast<size_t>(rows));
    for (int i = 0; i < rows; ++i) idx[size_t(i)] = uint32_t(i);
    std::vector<uint16_t> h4(size_t(rows) * 4 * kH, 0x3C00);
    const bool did = vr::vision_inject_mhc_guarded_host(reinterpret_cast<const uint16_t*>(res.rx[size_t(r)].data()), idx.data(),
                                                        idx.data(), h4.data(), rows, kH, &res.comp[size_t(r)], vseq);
    CHECK(did == want, "rank %d injected %d, want %d", r, did, want);
    for (int i = 0; i < rows && want; ++i) {
        for (int s = 0; s < 4; ++s) {
            CHECK(std::memcmp(&h4[(size_t(i) * 4 + size_t(s)) * kH], &img[size_t(i) * kRow], kRow) == 0, "row %d differs", i);
        }
    }
    if (!want) CHECK(std::all_of(h4.begin(), h4.end(), [](uint16_t v) { return v == 0x3C00; }), "bytes of a failed transfer");
}

void test_switch() {
    for (const char* name : {"DS41_TP3_VISION_ROCE", "DS41_VISION_ROCE_BCAST", "DS41_RING4_VISION_ROCE"}) unsetenv(name);
    CHECK(!vr::env_tp3_vision_roce(), "off unless asked for");
    for (const char* v : {"", "0", "2", "on", "true", " 1", "1 "}) {
        setenv("DS41_TP3_VISION_ROCE", v, 1);
        CHECK(!vr::env_tp3_vision_roce(), "only a plain 1 turns it on, not '%s'", v);
    }
    // Every combination of the three switches, on every kind of cluster.
    for (int bits3 = 0; bits3 < 8; ++bits3) {
        const bool tp3 = bits3 & 1, bcast = bits3 & 2, ring4 = bits3 & 4;
        setenv("DS41_TP3_VISION_ROCE", tp3 ? "1" : "0", 1);
        setenv("DS41_VISION_ROCE_BCAST", bcast ? "1" : "0", 1);
        setenv("DS41_RING4_VISION_ROCE", ring4 ? "1" : "0", 1);
        const auto wants = [&](int world, bool is_ring4) {
            return vr::vision_roce_requested(vr::env_vision_roce_mesh(world), vr::env_ring4_vision_roce(), is_ring4);
        };
        CHECK(wants(3, false) == tp3, "three ranks follow their own switch only");
        CHECK(wants(4, false) == bcast && wants(4, true) == ring4, "four ranks do not see it");
        CHECK(vr::env_vision_local_staging(4) == bcast && vr::env_vision_local_staging(1) == bcast, "staging as before");
        CHECK(!vr::env_vision_local_staging(3), "three ranks stage as before, whatever is set");
    }
    for (const char* name : {"DS41_TP3_VISION_ROCE", "DS41_VISION_ROCE_BCAST", "DS41_RING4_VISION_ROCE"}) unsetenv(name);

    for (const uint64_t base : {0ull, 1ull, 0x123456789ABCDEF0ull, ~0ull}) {
        CHECK(ds41::fold_tp3_vision_roce_startup_agreement(base, false) == base, "off leaves the digest alone");
        const uint64_t on = ds41::fold_tp3_vision_roce_startup_agreement(base, true);
        CHECK(on != base && on != ds41::fold_ring4_vision_roce_startup_agreement(base, true) &&
              on != ds41::fold_vision_roce_bcast_startup_agreement(base, true), "a tag of its own");
    }
    CHECK(ds41::tp::tp_feature_policy(2).vision_roce_bcast && ds41::tp::tp_feature_policy(3).vision_roce_bcast &&
          ds41::tp::tp_feature_policy(4).vision_roce_bcast && !ds41::tp::tp_feature_policy(1).vision_roce_bcast,
          "worlds");
    std::printf("[PASS] test_switch\n");
}

// The real vision_roce_transport_state(): TCP whenever one condition is missing, never TCP after a fault.
void test_gate() {
    Rig g(1u << 16);
    using S = vr::VisionTransportState;
    Mesh& m = g.mesh[0];
    CHECK(m.vision_roce_transport_state() == S::Ready && m.vision_roce_bcast_active(), "ready");
    const auto with = [&](bool& flag, bool v, S want, const char* what) {
        const bool old = flag;
        flag = v;
        CHECK(m.vision_roce_transport_state() == want, "%s", what);
        flag = old;
    };
    with(m.vision_roce_bcast_requested_, false, S::Disabled, "switched off");
    with(m.vision_roce_bcast_enabled_, false, S::Unavailable, "the ranks do not agree");
    with(m.ring_direct_, false, S::Unavailable, "no ring");
    with(m.ring_proxy_.direct, false, S::Unavailable, "no Direct-MR");
    with(m.tp_policy_.vision_roce_bcast, false, S::Unavailable, "no policy");
    // DS41_RING4_VISION_ROCE does not count without a ring of four.
    m.vision_roce_bcast_requested_ = false;
    m.ring4_vision_roce_requested_ = true;
    CHECK(m.vision_roce_transport_state() == S::Disabled, "not a ring4");
    m.vision_roce_bcast_requested_ = true;
    g.c.ctrl(0)->fault = kRingStatusTimeout;
    CHECK(m.vision_roce_transport_state() == S::Faulted, "faulted");
    const auto plan = vr::plan_vision_roce_bcast_rows_state(8, kRow, m.vision_roce_chunk_cap_bytes(), m.vision_roce_transport_state());
    CHECK(plan.is_fatal() && !plan.use_roce(), "no silent way back to TCP");
    CHECK(!m.ring_bcast_root0_bytes(g.ds.data(), nullptr, 16, 16, kStream) && m.poisoned_, "a faulted ring takes nothing");
    std::printf("[PASS] test_gate\n");
}

void test_sizes() {
    uint32_t vseq = 0;
    for (const bool rsbal : {true, false}) {
        Rig g(1u << 17, 0, rsbal);
        g.c.direct_fabric.start_async(11 + rsbal);
        for (const size_t n : {size_t(1), size_t(2), size_t(15), size_t(16), size_t(17), size_t(255), size_t(4095), size_t(4096),
                               size_t(4097), kRow, 3 * kRow, 5 * kRow + 2, size_t(65536), size_t(65537), size_t(131071),
                               size_t(131072), size_t(131073), 40 * kRow + 6}) {
            for (const size_t cap : {size_t(131072), size_t(40960), size_t(12345)}) {
                for (const size_t shift : {size_t(0), size_t(3)}) {
                    const auto img = image(n * 31 + cap + shift, n);
                    ++vseq;
                    check_exact(broadcast(g, img, cap, vseq, shift), img, vseq);
                }
            }
        }
        CHECK(g.c.direct_fabric.early_writes == 0u && g.c.direct_fabric.overwrites == 0u, "a payload came too early");
    }
    std::printf("[PASS] test_sizes (%u broadcasts, with and without RSBAL)\n", vseq);
}

// Every BF16 pattern: denormals, both zeros, infinities and NaNs with payloads. Bytes are moved, nothing is computed.
void test_every_bf16_value() {
    Rig g(1u << 16);
    const size_t rows = (65536 + ds41::kHiddenSize - 1) / ds41::kHiddenSize;
    std::vector<uint8_t> img(rows * kRow);
    for (size_t i = 0; i < img.size() / 2; ++i) {
        const auto v = uint16_t(i);
        std::memcpy(&img[2 * i], &v, 2);
    }
    const Result res = broadcast(g, img, 6 * kRow, 9);
    check_exact(res, img, 9);
    for (int r = 1; r < 3; ++r) check_injection(res, r, img, 9, true);
    std::printf("[PASS] test_every_bf16_value\n");
}

// The plan of the engine for the largest chunk of one forward, with small slots so that it has the most ring chunks.
void test_most_chunks() {
    Rig g(kRow);
    g.c.direct_fabric.cqe_delay_us = 200;
    const auto plan = vr::plan_vision_roce_bcast_rows_state(64, kRow, g.mesh[0].vision_roce_chunk_cap_bytes(),
                                                            g.mesh[0].vision_roce_transport_state());
    CHECK(plan.use_roce() && plan.num_chunks == vr::kVisionRoceMaxChunks, "64 chunks");
    CHECK(vr::validate_wire_roce_header(vr::make_wire_roce_header(plan), 64, kRow, g.mesh[1].vision_roce_chunk_cap_bytes()),
          "a worker accepts the header");
    CHECK(!vr::plan_vision_roce_bcast_rows_state(65, kRow, kRow, vr::VisionTransportState::Ready).use_roce(), "then TCP");
    const auto img = image(77, plan.total_bytes);
    const int before = root_releases;
    check_exact(broadcast(g, img, plan.chunk_cap_bytes, 3), img, 3);
    CHECK(root_releases - before == 64, "rank 0 releases a slot per chunk");
    CHECK(g.c.direct_fabric.payload_bytes == 2 * img.size(), "two copies on the wire");
    CHECK(g.c.direct_fabric.posts[1] + g.c.direct_fabric.posts[2] <= 64 * 2 * 2, "the workers send grants only");
    std::printf("[PASS] test_most_chunks\n");
}

// Broadcasts between decode ops, over the wrap of the 64-bit sequence. A slot that rank 0 kept would stop the
// ring two ops later.
void test_between_other_ops(uint64_t initial_seq, bool shared_port) {
    Rig g(17 * 5120 * 4, initial_seq, true, shared_port);
    g.c.direct_fabric.start_async(initial_seq + 5);
    uint32_t vseq = 0;
    for (uint64_t i = 0; i < 60; ++i) {
        const auto img = image(i, (1 + i % 9) * kRow + (i % 2));
        ++vseq;
        check_exact(broadcast(g, img, i % 3 == 0 ? size_t(1) << 18 : 2 * kRow, vseq), img, vseq);
        on_ranks([&](int r) {
            for (uint64_t k = 0; k < i % 5; ++k) g.allreduce(r, 5120 * (1 + k), i * 8 + k);
            if (i % 4 == 1) g.two_waves(r, 17, i * 100);
        });
    }
    for (int r = 0; r < 3; ++r) CHECK(g.c.ctrl(r)->fault == 0u && g.ds[size_t(r)].fault_cached == 0u, "fault rank %d", r);
    CHECK(g.c.direct_fabric.early_writes == 0u && g.c.direct_fabric.overwrites == 0u, "a payload came too early");
    std::printf("[PASS] test_between_other_ops (first seq %llu, %s)\n", (unsigned long long)initial_seq,
                shared_port ? "one port" : "triangle");
}

// A worker that comes late: rank 0 must not write into a slot that the worker still reads.
void test_late_worker() {
    Rig g(4 * kRow);
    const auto img = image(5, 24 * kRow);
    std::array<bool, 3> ok{};
    std::array<std::vector<uint8_t>, 3> rx;
    std::array<ds41::vision::VisionRxCompletion, 3> comp{};
    on_ranks([&](int r) {
        if (r == 2) std::this_thread::sleep_for(std::chrono::milliseconds(80));
        rx[size_t(r)].resize(img.size());
        ok[size_t(r)] = g.mesh[size_t(r)].ring_bcast_root0_bytes(r ? nullptr : img.data(), r ? rx[size_t(r)].data() : nullptr,
                                                                 img.size(), 4 * kRow, kStream, 1, r ? &comp[size_t(r)] : nullptr);
    });
    for (int r = 1; r < 3; ++r) CHECK(ok[size_t(r)] && rx[size_t(r)] == img, "rank %d", r);
    CHECK(g.c.direct_fabric.early_writes == 0u && g.c.direct_fabric.overwrites == 0u, "written before the grant");
    std::printf("[PASS] test_late_worker\n");
}

// The second image fails while the slab still holds a mix. The worker behind the fault injects nothing.
void test_faults() {
    const auto img = image(1234, 16 * kRow);
    const size_t cap = 4 * kRow; // four chunks, two rails each
    wait_timeout_ms = 100;
    int cases = 0;
    for (int worker = 1; worker < 3; ++worker) {
        for (uint32_t rail = 0; rail < 2; ++rail) {
            for (uint64_t chunk = 1; chunk <= 4; ++chunk, ++cases) {
                Rig g(1u << 16);
                g.c.direct_fabric.lose = [=](const DirectFabric::Write& w) {
                    return w.n > 0 && w.dst == worker && w.rail == rail && w.seq == chunk;
                };
                const Result res = broadcast(g, img, cap, 50);
                CHECK(!completed(res, worker, 50), "worker %d missed rail %u of chunk %d", worker, rail, int(chunk));
                CHECK(res.comp[size_t(worker)].status == ds41::vision::kVisionRxFault, "status");
                check_injection(res, worker, img, 50, false);
                const int other = 3 - worker;
                check_injection(res, other, img, 50, completed(res, other, 50));
                CHECK(g.mesh[size_t(worker)].vision_roce_transport_state() == vr::VisionTransportState::Faulted, "sticky");
            }
        }
    }
    // Every post of rank 0 fails once: one flag and data write per rail and worker.
    for (int nth = 0; nth < 16; ++nth, ++cases) {
        Rig g(1u << 16);
        g.c.direct_fabric.fail_at = nth;
        g.c.direct_fabric.fail_rank = 0;
        const Result res = broadcast(g, img, cap, 60);
        CHECK(g.c.ctrl(0)->fault != 0u, "rank 0 must notice post %d", nth);
        CHECK(!completed(res, 1, 60) || !completed(res, 2, 60), "somebody misses post %d", nth);
        for (int r = 1; r < 3; ++r) check_injection(res, r, img, 60, completed(res, r, 60));
    }
    // A completion queue error on any rank.
    for (int bad = 0; bad < 3; ++bad, ++cases) {
        Rig g(1u << 16);
        g.c.direct_fabric.cq_error_rank = bad;
        const Result res = broadcast(g, img, cap, 70);
        CHECK(g.c.ctrl(bad)->fault != 0u, "rank %d must notice", bad);
        for (int r = 1; r < 3; ++r) check_injection(res, r, img, 70, completed(res, r, 70));
    }
    // A fault that is there before: the kernels change nothing and the record says so.
    {
        Rig g(1u << 16);
        for (auto& d : g.ds) d.fault_cached = 1u;
        const Result res = broadcast(g, img, cap, 80);
        CHECK(g.c.direct_fabric.payload_bytes == 0u, "nothing is sent");
        for (int r = 1; r < 3; ++r) {
            CHECK(std::all_of(res.rx[size_t(r)].begin(), res.rx[size_t(r)].end(), [](uint8_t v) { return v == kOld; }), "untouched");
            check_injection(res, r, img, 80, false);
        }
        ++cases;
    }
    wait_timeout_ms = 1500;
    std::printf("[PASS] test_faults (%d cases)\n", cases);
}

void test_bad_arguments() {
    Rig g(1u << 16);
    Mesh& root = g.mesh[0];
    Mesh& worker = g.mesh[1];
    uint8_t buf[32]{};
    CHECK(root.ring_bcast_root0_bytes(nullptr, nullptr, 0, 0, kStream), "nothing to do");
    CHECK(!root.ring_bcast_root0_bytes(nullptr, buf, 32, 32, kStream) && !worker.ring_bcast_root0_bytes(buf, nullptr, 32, 32, kStream),
          "null buffers");
    root.world_size_ = 1;
    CHECK(!root.ring_bcast_root0_bytes(buf, nullptr, 32, 32, kStream), "one rank");
    root.world_size_ = 5;
    CHECK(!root.ring_bcast_root0_bytes(buf, nullptr, 32, 32, kStream), "five ranks");
    root.world_size_ = 3;
    CHECK(!root.poisoned_ && !worker.poisoned_ && root.pending_streams == 0, "refused before anything started");
    CHECK(!root.ring_bcast_root0_bytes(buf, nullptr, 32, (1u << 16) + 1, kStream) && root.poisoned_, "chunk above the slot");
    CHECK(!worker.ring_bcast_root0_bytes(nullptr, buf, 32, 0, kStream) && worker.poisoned_, "no chunk size");
    for (int r = 0; r < 3; ++r) CHECK(g.c.ctrl(r)->gpu_seq_counter == 0u, "no op was opened");
    std::printf("[PASS] test_bad_arguments\n");
}

// The host executor of the header knows three ranks as well.
void test_host_executor() {
    for (const bool pipeline : {false, true}) {
        Cluster3 c(true, 1u << 16, 1u << 16, 1u << 16, ~0ull - 7);
        c.direct_fabric.start_async(3);
        for (uint32_t i = 1; i <= 40; ++i) {
            const auto img = image(i, i * 4001);
            std::array<std::vector<uint8_t>, 3> rx;
            std::array<ds41::vision::VisionRxCompletion, 3> comp{};
            on_ranks([&](int r) {
                rx[size_t(r)].resize(img.size());
                uint32_t chunks = 0;
                CHECK(vr::ring_host_bcast_root0_bytes(c.ctrl(r), r ? nullptr : img.data(), r ? rx[size_t(r)].data() : nullptr, img.size(),
                                                      30001, kRingFlagDefault, 1500, &chunks, pipeline, r ? &comp[size_t(r)] : nullptr, i),
                      "rank %d broadcast %u fault %u", r, i, c.ctrl(r)->fault);
                CHECK(chunks == (img.size() + 30000) / 30001, "chunks");
            });
            for (int r = 1; r < 3; ++r) CHECK(rx[size_t(r)] == img && ds41::vision::vision_rx_completion_valid(comp[size_t(r)], i), "rank %d", r);
        }
    }
    std::printf("[PASS] test_host_executor\n");
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    test_switch();
    test_gate();
    test_sizes();
    test_every_bf16_value();
    test_most_chunks();
    test_between_other_ops(0, false);
    test_between_other_ops(~0ull - 40, false);
    test_between_other_ops(100, true);
    test_late_worker();
    test_faults();
    test_bad_arguments();
    test_host_executor();
    std::printf("ALL PASS\n");
}
