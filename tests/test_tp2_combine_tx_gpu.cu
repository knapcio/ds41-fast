// tests/test_tp2_combine_tx_gpu.cu - DS41_TP2_COMBINE_TX on one GB10, without a second rank.
//
// 1. The combine that writes the send buffer leaves the bytes that the plain combine and the staging kernels leave there, and
//    the same request for the ring: slot fields, sequence numbers, state on the device. Also with rows that the cold shield
//    has cut and with a fault of the offload.
// 2. The bytes are complete when the doorbell rings: a host thread copies the buffer as soon as it sees the signal.
// 3. Without a send credit nothing is written and nothing is signalled, with a ring fault the same, for good.
// Then the times of both, from the partials to the signal.
//
// Exit code: 0 = no difference, 1 = a difference or a CUDA error.
#include "ds41_tp2_split_moe.cuh"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {
namespace sp   = ds41::tp2_split_moe;
namespace ring = ds41::comm;

#define CHECK_CUDA(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

constexpr int    kH     = 5120;
constexpr int    kMaxM  = 64;
constexpr size_t kGuard = 64;
constexpr size_t kElems = static_cast<size_t>(kMaxM) * kH + kGuard;
constexpr auto   kOp    = ring::GpuDirectRingOp::ALLREDUCE_F32_1HOP;
constexpr uint32_t kFlags = ring::kRingFlagInlineHint;

template <class T> T* dev(size_t n) { T* p = nullptr; CHECK_CUDA(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> T* host(size_t n) {
    void* p = nullptr;
    CHECK_CUDA(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped));
    std::memset(p, 0, n * sizeof(T));
    return static_cast<T*>(p);
}

// One end of a ring: the control block, its mirror on the device, and three send buffers.
struct End {
    ring::GpuDirectRingControl* ctrl = host<ring::GpuDirectRingControl>(1);
    ring::GpuRingDevState*      ds   = dev<ring::GpuRingDevState>(1);
    float*                      tx[ring::kGpuDirectRingSlots]{};
    sp::Tp2CombineState*        state = dev<sp::Tp2CombineState>(1);
    float*                      sum   = dev<float>(kElems);

    End() {
        for (auto& t : tx) t = host<float>(kElems);
        reset();
    }
    void reset() {
        std::memset(static_cast<void*>(ctrl), 0, sizeof(*ctrl));
        ctrl->world_size = 2u;
        ctrl->num_slots  = ring::kGpuDirectRingSlots;
        ctrl->direct_mr_enabled = 1u;
        ring::GpuRingDevState h{};
        h.direct_mr_enabled = 0xFFFFFFFFu; // as in the engine: the first kernel reads the settings from the host
        for (uint32_t i = 0; i < ring::kGpuDirectRingSlots; ++i) h.tx_buf[i] = reinterpret_cast<uint8_t*>(tx[i]);
        CHECK_CUDA(cudaMemcpy(ds, &h, sizeof(h), cudaMemcpyHostToDevice));
        clear();
    }
    void clear() { for (auto& t : tx) std::memset(t, 0xCD, kElems * sizeof(float)); }
    ring::GpuRingDevState mirror() const {
        ring::GpuRingDevState h{};
        CHECK_CUDA(cudaMemcpy(&h, ds, sizeof(h), cudaMemcpyDeviceToHost));
        return h;
    }
    void credit(uint64_t seq) { // what the proxy writes once the data of `seq` is out
        __atomic_store_n(&ctrl->slots[ring::ring_slot_index(seq)].send_done_seq, seq, __ATOMIC_RELEASE);
    }
    sp::Tp2CombineTx sink() const { return {ctrl, ds, kOp, kFlags}; }
};

struct Input {
    float*    shared   = dev<float>(kElems);
    float*    partials = dev<float>(static_cast<size_t>(kMaxM) * 6 * kH);
    uint32_t* fault    = host<uint32_t>(1);
    ds41::cold_shield::Rows* rows = dev<ds41::cold_shield::Rows>(1);
    std::vector<float> h_shared, h_partials;
    std::mt19937 rng{7};

    void fill(int M) {
        std::uniform_real_distribution<float> u(-3.0f, 3.0f);
        h_shared.resize(static_cast<size_t>(M) * kH);
        h_partials.resize(static_cast<size_t>(M) * 6 * kH);
        for (float& v : h_shared) v = u(rng);
        for (float& v : h_partials) v = u(rng) * 0.01f;
        upload();
    }
    void upload() { // the combine drops the partials from the L2 cache, so they are gone after each run
        CHECK_CUDA(cudaMemcpy(shared, h_shared.data(), h_shared.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(partials, h_partials.data(), h_partials.size() * 4, cudaMemcpyHostToDevice));
    }
};

void combine(End& e, const Input& in, int M, cudaStream_t s, bool direct, const ds41::cold_shield::Rows* shield, bool discard) {
    CHECK_CUDA(sp::launch_tp2_canonical_combine_f32(
        in.shared, in.partials, e.sum, M, kH, s, discard, in.fault, 0, 0, shield, e.state,
        direct ? e.sink() : sp::Tp2CombineTx{}));
    if (direct) return;
    // The staged path of the all-reduce behind the MoE, as the engine launches it.
    const uint64_t n = static_cast<uint64_t>(M) * kH;
    if (n <= 15360u) {
        ring::ds41_ring_stage_and_signal_f32_kernel<<<1, n > 10240u ? 1024 : 512, 0, s>>>(e.ctrl, e.sum, kOp, n, kFlags, e.ds);
    } else {
        ring::ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, s>>>(e.ctrl, e.ds);
        ring::ds41_ring_stage_tx_f32_kernel<<<std::min<int>(48, (n / 4 + 255) / 256), 256, 0, s>>>(e.ctrl, e.sum, n, e.ds);
        ring::ds41_ring_signal_ready_kernel<<<1, 1, 0, s>>>(e.ctrl, kOp, n, 4u, kFlags, e.ds);
    }
    CHECK_CUDA(cudaGetLastError());
}

void check_same_request(const End& a, const End& b) {
    CHECK(a.ctrl->gpu_seq_counter == b.ctrl->gpu_seq_counter && a.ctrl->fault == b.ctrl->fault);
    const auto ma = a.mirror(), mb = b.mirror();
    CHECK(ma.gpu_seq_counter == mb.gpu_seq_counter && ma.fault_cached == mb.fault_cached);
    CHECK(ma.direct_mr_enabled == mb.direct_mr_enabled);
    for (uint32_t i = 0; i < ring::kGpuDirectRingSlots; ++i) {
        const auto &x = a.ctrl->slots[i], &y = b.ctrl->slots[i];
        CHECK(x.gpu_ready_seq == y.gpu_ready_seq && x.op == y.op && x.flags == y.flags && x.elem_count == y.elem_count &&
              x.dtype_bytes == y.dtype_bytes);
        CHECK(ma.slot_op[i] == mb.slot_op[i] && ma.slot_flags[i] == mb.slot_flags[i]);
        CHECK(std::memcmp(a.tx[i], b.tx[i], kElems * sizeof(float)) == 0); // also what no kernel may touch
    }
}

void same_bytes(End& staged, End& direct, Input& in, cudaStream_t s) {
    int runs = 0;
    for (const int M : {1, 2, 3, 4, 5, 6, 8, 11, 16, 17, 33, 64}) {
        for (int kind = 0; kind < 3; ++kind) { // plain, rows cut by the cold shield, a fault of the offload
            ds41::cold_shield::Rows r{};
            r.rows = std::min(M, 6);
            r.live = std::max(1, r.rows / 2);
            CHECK_CUDA(cudaMemcpy(in.rows, &r, sizeof(r), cudaMemcpyHostToDevice));
            const auto* const shield = kind == 1 ? in.rows : nullptr;
            *in.fault = kind == 2 ? sp::kTp2FaultIoError : sp::kTp2FaultNone;
            staged.reset();
            direct.reset();
            for (uint64_t seq = 1; seq <= 7; ++seq) { // more than twice around the slots
                in.fill(M);
                staged.clear();
                direct.clear();
                combine(staged, in, M, s, false, shield, true);
                CHECK_CUDA(cudaStreamSynchronize(s));
                in.upload();
                combine(direct, in, M, s, true, shield, true);
                CHECK_CUDA(cudaStreamSynchronize(s));
                std::vector<float> want(static_cast<size_t>(M) * kH);
                sp::canonical_combine_f32_host(in.h_shared.data(), in.h_partials.data(), want.data(), M, kH, *in.fault, 0, 0,
                                               kind == 1 ? &r : nullptr);
                CHECK(std::memcmp(direct.tx[ring::ring_slot_index(seq)], want.data(), want.size() * 4) == 0);
                CHECK(direct.ctrl->slots[ring::ring_slot_index(seq)].gpu_ready_seq == seq);
                check_same_request(staged, direct);
                staged.credit(seq);
                direct.credit(seq);
                ++runs;
            }
        }
    }
    *in.fault = sp::kTp2FaultNone;
    std::printf("same bytes and same request in %d runs\n", runs);
}

// The network card reads the buffer once the proxy has seen the doorbell, not once the kernel has ended.
void complete_at_the_signal(End& e, Input& in, cudaStream_t s) {
    constexpr int kM = 6, kRuns = 400;
    e.reset();
    in.fill(kM);
    std::vector<float> want(static_cast<size_t>(kM) * kH), got(want.size());
    sp::canonical_combine_f32_host(in.h_shared.data(), in.h_partials.data(), want.data(), kM, kH);
    for (uint64_t seq = 1; seq <= kRuns; ++seq) {
        auto& slot = e.ctrl->slots[ring::ring_slot_index(seq)];
        float* const tx = e.tx[ring::ring_slot_index(seq)];
        std::memset(tx, 0xCD, want.size() * 4);
        combine(e, in, kM, s, true, nullptr, false);
        while (__atomic_load_n(&slot.gpu_ready_seq, __ATOMIC_ACQUIRE) != seq) {}
        std::memcpy(got.data(), tx, want.size() * 4);
        CHECK(std::memcmp(got.data(), want.data(), want.size() * 4) == 0);
        e.credit(seq);
    }
    CHECK_CUDA(cudaStreamSynchronize(s));
    std::printf("complete at the signal in %d runs\n", kRuns);
}

void credit_and_ring_fault(End& e, Input& in, cudaStream_t s) {
    constexpr int kM = 5;
    e.reset();
    in.fill(kM);
    for (int i = 0; i < 3; ++i) combine(e, in, kM, s, true, nullptr, false);
    CHECK_CUDA(cudaStreamSynchronize(s));
    e.clear();
    combine(e, in, kM, s, true, nullptr, false); // the fourth needs the buffer of the first
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    const float untouched = e.tx[0][0];
    CHECK(cudaStreamQuery(s) == cudaErrorNotReady && std::memcmp(&untouched, "\xCD\xCD\xCD\xCD", 4) == 0);
    CHECK(__atomic_load_n(&e.ctrl->slots[0].gpu_ready_seq, __ATOMIC_ACQUIRE) == 1u);
    e.credit(1u);
    CHECK_CUDA(cudaStreamSynchronize(s));
    CHECK(e.ctrl->slots[0].gpu_ready_seq == 4u && e.tx[0][0] != untouched);

    e.clear();
    __atomic_store_n(&e.ctrl->fault, 1u, __ATOMIC_RELEASE);
    for (int i = 0; i < 2; ++i) combine(e, in, kM, s, true, nullptr, false);
    CHECK_CUDA(cudaStreamSynchronize(s));
    CHECK(e.ctrl->gpu_seq_counter == 4u && e.mirror().gpu_seq_counter == 4u && e.mirror().fault_cached == 1u);
    for (const float* t : e.tx) CHECK(std::memcmp(t, "\xCD\xCD\xCD\xCD", 4) == 0);
    std::printf("waits for the send credit, stays silent after a ring fault\n");
}

void times(End& e, Input& in, cudaStream_t s) {
    constexpr int kLayers = 40, kSteps = 60;
    for (const int M : {1, 2, 3, 4, 5, 6, 8, 11, 16, 32}) {
        double us[2] = {};
        in.fill(M);
        for (int round = 0; round < 4; ++round) {
            for (const bool direct : {false, true}) {
                e.reset();
                for (auto& slot : e.ctrl->slots) slot.send_done_seq = 1ull << 40;
                cudaGraph_t     g{};
                cudaGraphExec_t x{};
                CHECK_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                for (int l = 0; l < kLayers; ++l) combine(e, in, M, s, direct, nullptr, false);
                CHECK_CUDA(cudaStreamEndCapture(s, &g));
                CHECK_CUDA(cudaGraphInstantiate(&x, g, nullptr, nullptr, 0));
                for (int i = 0; i < 5; ++i) CHECK_CUDA(cudaGraphLaunch(x, s));
                CHECK_CUDA(cudaStreamSynchronize(s));
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < kSteps; ++i) CHECK_CUDA(cudaGraphLaunch(x, s));
                CHECK_CUDA(cudaStreamSynchronize(s));
                us[direct] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kSteps / 4;
                CHECK_CUDA(cudaGraphExecDestroy(x));
                CHECK_CUDA(cudaGraphDestroy(g));
            }
        }
        std::printf("%2d rows, %d layers in a graph: staged %7.1f us, direct %7.1f us, %+6.1f us per step\n",
                    M, kLayers, us[0], us[1], us[1] - us[0]);
    }
}
} // namespace

int main() {
    cudaStream_t s{};
    CHECK_CUDA(cudaStreamCreate(&s));
    End a, b;
    Input in;
    same_bytes(a, b, in, s);
    complete_at_the_signal(b, in, s);
    credit_and_ring_fault(b, in, s);
    times(b, in, s);
    std::printf("PASS\n");
    return 0;
}
