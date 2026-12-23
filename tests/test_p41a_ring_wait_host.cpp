#include "ds41_gpu_direct_ring.hpp"
#include "ds41_mhc_behind_ar.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

namespace {
using namespace ds41::comm;
namespace mhc = ds41::mhc_behind_ar;
using Op = GpuDirectRingOp;
constexpr unsigned H = ds41::kHiddenSize;

void test_staged_tx() {
    GpuDirectRingControl ctrl{};
    GpuRingDevState ds{};
    struct Hooks {
        bool decode_direct_mr_enabled;
        GpuDirectRingControl* direct_mr_ring_ctrl_dev;
        GpuRingDevState* direct_mr_ring_dev_state;
        bool direct_mr_finish_fused_mhc_epilogue;
        std::function<bool(size_t, bool, RingArSite, uint32_t&, uint32_t&)> direct_mr_select_op;
    } hooks{true, &ctrl, &ds, true, {}};
    uint32_t flags = 0;
    assert(ring_p41a_stage_op(hooks, true, 6, H, RingArSite::Moe, flags) == Op::NONE);
    Op selected = Op::ALLREDUCE_F32_1HOP;
    bool available = true;
    RingArSite site = RingArSite::Attention;
    hooks.direct_mr_select_op = [&](size_t n, bool exact, RingArSite s, uint32_t& op, uint32_t& f) {
        assert(n == 6 * H && exact && s == site);
        op = static_cast<unsigned>(selected);
        f = kRingFlagDefault;
        return available;
    };
    assert(ring_p41a_stage_op(hooks, false, 6, H, site, flags) == Op::NONE);
    assert(ring_p41a_stage_op(hooks, true, 6, H + 1, site, flags) == Op::NONE);
    assert(ring_p41a_stage_op(hooks, true, 9, H, site, flags) == Op::NONE);
    hooks.direct_mr_finish_fused_mhc_epilogue = false;
    assert(ring_p41a_stage_op(hooks, true, 6, H, site, flags) == Op::NONE);
    hooks.direct_mr_finish_fused_mhc_epilogue = true;
    available = false;
    assert(ring_p41a_stage_op(hooks, true, 6, H, site, flags) == Op::NONE);
    available = true;
    selected = Op::ALLGATHER_BF16_1HOP;
    assert(ring_p41a_stage_op(hooks, true, 6, H, site, flags) == Op::NONE);
    ctrl.gpu_seq_counter = ctrl.initial_seq = UINT64_MAX - 2;
    ctrl.direct_mr_enabled = 1;
    std::vector<float> input(6 * H), tx(3 * input.size());
    for (unsigned i = 0; i < 3; ++i) {
        ctrl.slots[i].tx_buf = reinterpret_cast<uint8_t*>(tx.data() + i * input.size());
        ctrl.slots[i].tx_capacity_bytes = input.size() * sizeof(float);
    }
    for (unsigned step = 0; step < 9; ++step) {
        selected = step % 2 ? Op::ALLREDUCE_F32_1HOP : Op::RS_F32_AG_BF16_2ROUND;
        site = step % 3 ? RingArSite::Attention : RingArSite::Moe; // the staged producer passes on the caller's site
        Op op = ring_p41a_stage_op(hooks, true, 6, H, site, flags);
        assert(op == selected && flags == kRingFlagDefault);
        for (size_t j = 0; j < input.size(); ++j) input[j] = float(j) - step;
        uint64_t seq = 0;
        assert(ring_host_try_stage_and_submit_f32(&ctrl, input.data(), op, input.size(), flags, &seq));
        auto& slot = ctrl.slots[step % 3];
        assert(seq == ctrl.initial_seq + step + 1 && slot.gpu_ready_seq == seq);
        assert(slot.flags == flags && slot.op == op && slot.elem_count == input.size());
        assert(std::memcmp(input.data(), slot.tx_buf, slot.tx_capacity_bytes) == 0);
        ring_host_store_release(&slot.send_done_seq, seq);
    }
    const auto last = ctrl.gpu_seq_counter;
    ctrl.fault = kRingStatusTimeout;
    assert(!ring_host_try_stage_and_submit_f32(&ctrl, input.data(), selected, input.size(), flags, nullptr));
    assert(ctrl.gpu_seq_counter == last);
}

void test_dispatch() {
    assert(!ring_p41a_enabled(nullptr));
    for (const char* bad : {"", "0", "01", "true", "1 "}) assert(!ring_p41a_enabled(bad));
    assert(ring_p41a_enabled("1"));
    for (unsigned m = 0; m <= 128; ++m) {
        const bool eligible = m >= 1 && m <= 8;
        assert(ring_p41a_shape(m * H) == eligible);
        assert(!ring_p41a_shape(m * H + 1));
        assert(mhc::use_p41a_split40(m, H, true, true) == eligible);
        assert(!mhc::use_p41a_split40(m, H, false, true));
        assert(!mhc::use_p41a_split40(m, H, true, false));
        assert(!mhc::use_p41a_split40(m, H - 64, true, true));
    }
    GpuRingDevState ds{};
    ds.initial_seq = UINT64_MAX - 2;
    for (Op op : {Op::ALLREDUCE_F32_1HOP, Op::RS_F32_AG_BF16_2ROUND}) {
        for (unsigned step = 1; step <= 9; ++step) {
            ds.gpu_seq_counter = ds.initial_seq + step;
            const unsigned slot = (step - 1) % 3;
            ds.slot_op[slot] = static_cast<unsigned>(op);
            ds.p41a_compact_wait = 1;
            ds.direct_mr_enabled = 1;
            assert(ring_p41a_compact(&ds, 0, 6 * H, op));
            assert(!ring_p41a_compact(&ds, 1, 6 * H, op));
            assert(!ring_p41a_compact(nullptr, 0, 6 * H, op));
            assert(!ring_p41a_compact(&ds, 0, 6 * H - 1, op));
            ds.p41a_compact_wait = 0;
            assert(!ring_p41a_compact(&ds, 0, 6 * H, op));
            ds.p41a_compact_wait = 1;
            for (unsigned dmr : {0u, UINT32_MAX}) {
                ds.direct_mr_enabled = dmr;
                assert(!ring_p41a_compact(&ds, 0, 6 * H, op));
            }
            ds.direct_mr_enabled = 1;
            ds.slot_op[slot] = static_cast<unsigned>(Op::ALLGATHER_BF16_1HOP);
            assert(!ring_p41a_compact(&ds, 0, 6 * H, op));
            assert(!ring_p41a_compact(&ds, 0, 6 * H, Op::ALLGATHER_BF16_1HOP));
        }
    }
}

// Compare every K16 fragment with the original block/stream loop, including
// the two A matrices now supplied together by one ldmatrix.x4.
void test_split40() {
    std::array<unsigned, 4 * H> visits{};
    for (int sk = 0; sk < 40; ++sk) {
        int step = 0;
        for (int block = 2 * sk; block < 2 * sk + 2; ++block) {
            for (int stream = 0; stream < 4; ++stream, ++step) {
                unsigned off = mhc::split40_step_offset(sk, step);
                for (int half = 0; half < 2; ++half) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int row = lane & 7;
                        const int swz = (half * 4 + lane / 8) ^ row;
                        const int col = (swz ^ row) * 8;
                        for (int j = 0; j < 8; ++j) {
                            unsigned ref = stream * H + block * 64 + half * 32 + lane / 8 * 8 + j;
                            assert(off + col + j == ref);
                            if (row == 0) ++visits[ref];
                        }
                    }
                }
            }
        }
    }
    for (auto v : visits) assert(v == 1);
    for (int m = 1; m <= 8; ++m) {
        std::vector<unsigned> stores(m * 24 * 40);
        for (int tile = 0; tile < 3; ++tile)
            for (int sk = 0; sk < 40; ++sk)
                for (int lane = 0; lane < 32; ++lane) {
                    int row = lane / 4, c = tile * 8 + 2 * (lane % 4);
                    if (row >= m) continue;
                    int idx = (row * 24 + c) * 40 + sk;
                    ++stores[idx];
                    ++stores[idx + 40];
                }
        for (auto v : stores) assert(v == 1);
    }
}

void test_unpack() {
    for (unsigned m = 1; m <= 8; ++m) {
        const unsigned n = m * H, qvec = n / 32;
        std::array<std::vector<uint16_t>, 4> bank;
        for (unsigned r = 0; r < 4; ++r) {
            bank[r].resize(n / 4);
            for (unsigned i = 0; i < n / 4; ++i)
                bank[r][i] = static_cast<uint16_t>(i * 193 + r * 7139);
        }
        for (unsigned rank = 0; rank < 4; ++rank) {
            GpuDirectRingSlot slot{};
            slot.aux_buf = reinterpret_cast<uint8_t*>(bank[rank].data());
            for (int p = 0; p < 3; ++p)
                slot.rx_buf[p] = reinterpret_cast<uint8_t*>(bank[ring_peer_rank(rank, p)].data());
            std::vector<uint16_t> ref(n);
            ring_host_unpack_bf16ag(slot, rank, nullptr, ref.data(), n);
            for (unsigned i = 0; i < n / 8; ++i) {
                unsigned q = ring_p41a_quarter(i, qvec), peer = q ^ rank;
                const auto* src = peer ? slot.rx_buf[peer - 1] : slot.aux_buf;
                assert(q == i / qvec);
                assert(std::memcmp(src + 16 * (i - q * qvec), ref.data() + 8 * i, 16) == 0);
            }
        }
    }
}
} // namespace

#ifdef __CUDACC__
#include "mhc_gpu_fixture.cuh"
namespace ds41::runtime {
namespace {
#define DS41_P41A_SPLIT40_IMPL
#include "ds41_mhc_behind_ar.hpp"

template<class T> struct DeviceBuffer {
    T* p = nullptr;
    explicit DeviceBuffer(size_t n) { CHECK_CUDA(cudaMalloc(&p, n * sizeof(T))); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { CHECK_CUDA(cudaFree(p)); }
    void upload(const T* src, size_t n) {
        CHECK_CUDA(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void read(T* dst, size_t n) const {
        CHECK_CUDA(cudaMemcpy(dst, p, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

// Replay distinct weights so a warm 2 MB matrix cannot hide the projection cost.
void test_projection_gpu(cudaStream_t stream) {
    constexpr int width = 4 * kHiddenSize, matrices = 2 * kNumLayers;
    constexpr int wsize = width * 24, per_row = 24 * 40 + 24;
    DeviceBuffer<__nv_bfloat16> input(8 * width);
    DeviceBuffer<float> bank(matrices * wsize), scale(3), bias(24), rsqrt(8);
    DeviceBuffer<float> output(matrices * 8 * per_row);
    DeviceBuffer<uint32_t> counter(32);
    std::mt19937 rng(41);
    std::vector<__nv_bfloat16> x(8 * width);
    for (auto& v : x) v = __float2bfloat16((int(rng() % 8192) - 4096) / 4096.f);
    input.upload(x.data(), x.size());
    std::vector<float> w(wsize);
    for (int l = 0; l < matrices; ++l) {
        for (auto& v : w) v = (int(rng() % 65536) - 32768) / 777777.f;
        CHECK_CUDA(cudaMemcpy(bank.p + l * wsize, w.data(), wsize * sizeof(float), cudaMemcpyHostToDevice));
    }
    float scales[] = {.015f, .02f, .01f}, biases[24], inv[8];
    for (int j = 0; j < 24; ++j) biases[j] = .01f * (j - 12);
    for (int m = 0; m < 8; ++m) inv[m] = .6f + .1f * m;
    scale.upload(scales, 3);
    bias.upload(biases, 24);
    rsqrt.upload(inv, 8);
    for (int m = 1; m <= 8; ++m) {
        const int n = m * matrices * per_row;
        std::vector<float> ref(n), got(n);
        for (bool candidate : {false, true}) {
            CHECK_CUDA(cudaMemset(counter.p, 0, sizeof(uint32_t)));
            CHECK_CUDA(cudaMemset(output.p, candidate ? 0x5a : 0xa5, n * sizeof(float)));
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int l = 0; l < matrices; ++l) {
                float* split = output.p + l * m * per_row;
                float* pre = split + m * 24 * 40;
                if (candidate) {
                    launch_p41a_or_paired(stream, true, input.p, bank.p + l * wsize,
                        split, m, kHiddenSize, counter.p, rsqrt.p, scale.p, pack::DTYPE_F32,
                        bias.p, pack::DTYPE_F32, pre, pre + 4 * m, pre + 8 * m);
                } else {
                    rt_mhc_project_hilo_tc_split40_kernel<1, true, true>
                        <<<dim3(3, 1, 40), 128, 0, stream>>>(input.p, bank.p + l * wsize,
                        split, m, kHiddenSize, counter.p, rsqrt.p, scale.p, pack::DTYPE_F32,
                        bias.p, pack::DTYPE_F32, pre, pre + 4 * m, pre + 8 * m);
                }
            }
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
            cudaEvent_t begin{}, end{};
            CHECK_CUDA(cudaEventCreate(&begin));
            CHECK_CUDA(cudaEventCreate(&end));
            std::array<float, 7> times{};
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            for (auto& ms : times) {
                CHECK_CUDA(cudaEventRecord(begin, stream));
                CHECK_CUDA(cudaGraphLaunch(exec, stream));
                CHECK_CUDA(cudaEventRecord(end, stream));
                CHECK_CUDA(cudaEventSynchronize(end));
                CHECK_CUDA(cudaEventElapsedTime(&ms, begin, end));
                uint32_t count;
                counter.read(&count, 1);
                assert(count == 0);
                output.read((candidate ? got : ref).data(), n);
                if (candidate) assert(std::memcmp(ref.data(), got.data(), n * sizeof(float)) == 0);
            }
            std::sort(times.begin(), times.end());
            std::printf("M=%d %s 80 projections median %.4f ms\n", m,
                        candidate ? "terms" : "paired", times[times.size() / 2]);
            CHECK_CUDA(cudaEventDestroy(begin));
            CHECK_CUDA(cudaEventDestroy(end));
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
        }
        std::printf("PASS P41A M=%d split40/pre/post/comb, 80 matrices, 7 replays, 0 bit diffs\n", m);
    }
}

// Pre-populate coherent payloads and flags. No NIC or model pack required.
void test_ring_gpu(cudaStream_t stream) {
    using namespace ds41::comm;
    for (unsigned m : {1u, 2u, 3u, 4u, 6u, 8u}) {
        const unsigned n = m * kHiddenSize;
        DeviceBuffer<GpuRingDevState> ds(1);
        DeviceBuffer<GpuDirectRingControl> ctrl(1);
        DeviceBuffer<float> src(n), tx(n), out(n);
        DeviceBuffer<uint16_t> quarters(n);
        std::vector<float> input(n), result(n);
        std::vector<uint16_t> raw(n);
        for (unsigned i = 0; i < n; ++i) {
            input[i] = (int(i) - 15000) / 123.f;
            raw[i] = static_cast<uint16_t>(i * 197 + m * 13);
        }
        src.upload(input.data(), n);
        quarters.upload(raw.data(), n);
        const unsigned unpack_blocks = (n / 8 + 255u) / 256u;
        for (int rank = 0; rank < 4; ++rank) {
            GpuDirectRingControl c{};
            GpuRingDevState d{};
            d.direct_mr_enabled = d.p41a_compact_wait = 1;
            d.rx_capacity_bytes = n * sizeof(float);
            d.self_rank = rank;
            d.tx_buf[0] = reinterpret_cast<uint8_t*>(tx.p);
            d.aux_buf[0] = reinterpret_cast<uint8_t*>(quarters.p + rank * (n / 4));
            for (int p = 0; p < 3; ++p) {
                d.rx_buf[0][p] = reinterpret_cast<uint8_t*>(quarters.p + ring_peer_rank(rank, p) * (n / 4));
                c.slots[0].peer_rx_flag[p][0].seq = 1;
            }
            c.slots[0].local_aux_ready_seq = 1;
            ctrl.upload(&c, 1);
            ds.upload(&d, 1);
            if (m <= 3u) {
                ds41_ring_stage_and_signal_f32_kernel<<<1, 1024, 0, stream>>>(ctrl.p, src.p,
                    GpuDirectRingOp::ALLREDUCE_F32_1HOP, n, kRingFlagDefault, ds.p);
                ds41_ring_wait_peer_flags_1thread_kernel<<<1, 256, 0, stream>>>(
                    ctrl.p, n * sizeof(float), 64, 0, ds.p, src.p, n * sizeof(float));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                ctrl.read(&c, 1);
                ds.read(&d, 1);
                assert(!d.fault_cached && !c.fault && d.gpu_seq_counter == 1 && c.slots[0].gpu_ready_seq == 1);
                tx.read(result.data(), n);
                assert(std::memcmp(input.data(), result.data(), n * sizeof(float)) == 0);
            }
            c.slots[0].gpu_ready_seq = 0;
            d.gpu_seq_counter = 0;
            d.fault_cached = 0;
            ctrl.upload(&c, 1);
            ds.upload(&d, 1);
            ds41_ring_stage_and_signal_f32_kernel<<<1, 1024, 0, stream>>>(ctrl.p, src.p,
                GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, n, kRingFlagDefault, ds.p);
            ds41_ring_wait_bf16ag_1thread_kernel<<<1, 256, 0, stream>>>(
                ctrl.p, n, 64, 0, ds.p, src.p, n * sizeof(float));
            ds41_ring_unpack_bf16ag_vec_kernel<<<unpack_blocks, 256, 0, stream>>>(ctrl.p, out.p, nullptr, n, 0, ds.p);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            ctrl.read(&c, 1);
            ds.read(&d, 1);
            assert(!d.fault_cached && !c.fault && d.gpu_seq_counter == 1 && c.slots[0].gpu_ready_seq == 1);
            tx.read(result.data(), n);
            assert(std::memcmp(input.data(), result.data(), n * sizeof(float)) == 0);
            out.read(result.data(), n);
            for (unsigned i = 0; i < n; ++i) {
                uint32_t bits;
                std::memcpy(&bits, &result[i], sizeof(bits));
                assert(bits == (uint32_t(raw[i]) << 16));
            }
            c.slots[0].local_aux_ready_seq = 0;
            ctrl.upload(&c, 1);
            ds41_ring_wait_bf16ag_1thread_kernel<<<1, 256, 0, stream>>>(
                ctrl.p, n, 4, 0, ds.p, src.p, n * sizeof(float));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            ds.read(&d, 1);
            ctrl.read(&c, 1);
            assert(d.fault_cached && c.fault == kRingStatusTimeout);
        }
    }
    std::puts("PASS P41A M=1..8 credited TX (1HOP+RSAG), compact wait, RSAG unpack and stale aux");
}
} // namespace
} // namespace ds41::runtime
#endif

int main() {
    test_dispatch();
    test_staged_tx();
    test_split40();
    test_unpack();
#ifdef __CUDACC__
    if (setenv("DS41_P41A_MHC_TERMS", "1", 1) != 0) return 1;
    cudaStream_t stream{};
    CHECK_CUDA(cudaStreamCreate(&stream));
    ds41::runtime::test_projection_gpu(stream);
    ds41::runtime::test_ring_gpu(stream);
    CHECK_CUDA(cudaStreamDestroy(stream));
#endif
    std::puts("PASS P41A decode gates, split40 fragment order and four-rank BF16 unpack (0 bit diffs)");
}
