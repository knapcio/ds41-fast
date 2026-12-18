// tests/test_ring_wide_copy_gpu.cu — GB10 bit-equality test and timing for the wide
// ALLGATHER_BYTES_1HOP stage/unpack kernels (DS41_RING_WIDE_COPY) vs the narrow ones.
//   ./test_ring_wide_copy_gpu          equality only
//   ./test_ring_wide_copy_gpu bench    plus timing, idle and against a busy compute stream
#include "ds41_gpu_direct_ring.hpp"
#include "../src/gpu_direct_ring.cpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include <atomic>
#include <thread>
#include <unistd.h>

using namespace ds41::comm;

#define CK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(r_)); std::exit(2); } } while (0)

__global__ void fill_kernel(uint32_t* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        uint32_t x = uint32_t(i) * 2654435761u + seed;
        x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;
        p[i] = x;
    }
}
// Short CTAs that fill every SM slot, like a prefill GEMM grid. dram != 0 also streams memory.
__global__ __launch_bounds__(256, 2) void busy_kernel(const float4* p, size_t n, float* out, int iters, int dram) {
    float a = threadIdx.x, b = 1.0001f;
    if (dram) {
        for (size_t i = blockIdx.x * size_t(256 * 64) + threadIdx.x; i < min(n, (blockIdx.x + 1) * size_t(256 * 64)); i += 256) {
            const float4 v = __ldcg(p + i);
            a += v.x + v.w;
        }
    }
    for (int i = 0; i < iters; ++i) { a = fmaf(a, b, 0.5f); b = fmaf(b, 0.9999f, 0.0001f); }
    if (a == 12345.0f) *out = a + b;
}

// Another process on the GPU makes a timing worthless, whatever the node lock says. Polls for the
// whole measurement, so a job that comes and goes inside it is caught as well.
struct GpuMonitor {
    std::atomic<bool> stop{false}, foreign{false};
    std::atomic<int> polls{0};
    std::thread t;
    static bool others() {
        FILE* f = popen("nvidia-smi --query-compute-apps=pid --format=csv,noheader", "r");
        if (!f) return true;
        int pid; bool bad = false;
        while (std::fscanf(f, "%d", &pid) == 1) bad |= pid != int(getpid());
        return pclose(f) != 0 || bad;
    }
    GpuMonitor() { foreign = others(); polls = 1; t = std::thread([this] { while (!stop) { if (others()) foreign = true; ++polls; } }); }
    bool clean() { stop = true; if (t.joinable()) t.join(); if (others()) foreign = true; return !foreign; }
    ~GpuMonitor() { clean(); }
};

int main(int argc, char** argv) {
    const bool bench = argc > 1 && !std::strcmp(argv[1], "bench");
    constexpr size_t cap = 12u << 20;
    GpuDirectRingAllocation slab{};
    if (!GpuDirectRingAllocator::allocate_raw(cap * 4, 0, 0, true, true, false, slab)) return 2;
    std::printf("slab: %s\n", GpuDirectRingAllocator::backend_name(slab.backend));
    auto* s = static_cast<uint8_t*>(slab.dev_ptr);
    uint8_t *in, *out;
    GpuRingDevState* ds;
    CK(cudaMalloc(&in, cap + 64)); CK(cudaMalloc(&out, cap * 4 + 64)); CK(cudaMalloc(&ds, sizeof(*ds)));
    float4* big; float* sink;
    const size_t big_n = (size_t(1) << 30) / 16;
    CK(cudaMalloc(&big, big_n * 16)); CK(cudaMalloc(&sink, 4)); CK(cudaMemset(big, 0, big_n * 16));
    cudaStream_t lo, hi;
    int least = 0, greatest = 0;
    CK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    CK(cudaStreamCreateWithPriority(&lo, cudaStreamNonBlocking, least));
    CK(cudaStreamCreateWithPriority(&hi, cudaStreamNonBlocking, greatest));

    std::vector<uint8_t> ref(cap * 4 + 64), got(cap * 4 + 64);
    auto state = [&](int rank) {
        GpuRingDevState h{};
        h.gpu_seq_counter = 7; h.initial_seq = 0; h.self_rank = rank;
        for (int i = 0; i < int(kGpuDirectRingSlots); ++i) {
            h.tx_buf[i] = s;
            for (int k = 0; k < 3; ++k) h.rx_buf[i][k] = s + cap * (k + 1);
        }
        CK(cudaMemcpy(ds, &h, sizeof(h), cudaMemcpyHostToDevice));
    };
    auto blocks = [](size_t bytes, int b) { return unsigned(std::min<size_t>(b, std::max<size_t>(1, ((bytes >> 4) + 255) / 256))); };
    auto stage = [&](bool wide, size_t n, int b, cudaStream_t st) {
        if (wide) ds41_ring_stage_tx_bytes_wide_kernel<<<blocks(n, b), 256, 0, st>>>(in, n, ds);
        else ds41_ring_stage_tx_bytes_kernel<<<blocks(n, b), 256, 0, st>>>(nullptr, in, n, ds);
    };
    auto unpack = [&](bool wide, size_t n, size_t stride, size_t off, int skip, int b, cudaStream_t st) {
        if (wide) ds41_ring_unpack_allgather_bytes_wide_kernel<<<blocks(n * 3, b), 256, 0, st>>>(out, n, stride, off, 0, 0, skip ? 3 : 4, ds);
        else ds41_ring_unpack_allgather_bytes_kernel<<<blocks(n * 3, b), 256, 0, st>>>(nullptr, out, n, stride, off, 0, skip, ds);
    };

    int cases = 0;
    const size_t sizes[] = {16, 4096, 49152, 1760 * 5376, 1757 * 5376, 2336 * 5376, 1760 * 528, 2 * 65536 + 48, cap};
    for (size_t n : sizes) for (int rank = 0; rank < 4; ++rank) for (int skip = 0; skip < 2; ++skip) for (int b : {1, 8, 16}) {
        state(rank);
        fill_kernel<<<64, 256>>>(reinterpret_cast<uint32_t*>(in), cap / 4, 11u + rank);
        auto run = [&](bool wide, std::vector<uint8_t>& dst) {
            fill_kernel<<<64, 256>>>(reinterpret_cast<uint32_t*>(s), cap, 99u);   // TX and RX slots
            CK(cudaMemset(out, 0xA5, cap * 4 + 64));
            stage(wide, n, b, 0);
            const size_t stride = std::min(cap, n + 4096), off = (n + 4096 <= cap) ? 4096 - 4096 % 16 : 0;
            unpack(wide, n, stride, stride > n ? std::min(off, stride - n) : 0, skip, b, 0);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(dst.data(), out, cap * 4 + 64, cudaMemcpyDeviceToHost));
        };
        std::vector<uint8_t> tx_ref(cap), tx_got(cap);
        run(false, ref); std::memcpy(tx_ref.data(), slab.host_ptr, cap);
        run(true, got);  std::memcpy(tx_got.data(), slab.host_ptr, cap);
        if (ref != got || tx_ref != tx_got) { std::printf("MISMATCH n=%zu rank=%d skip=%d b=%d\n", n, rank, skip, b); return 1; }
        ++cases;
    }
    std::printf("PASS wide ring copies: %d cases bit-identical\n", cases);

    { // Per-peer wait: real control block, flags raised late and out of order by the host.
        GpuDirectRingAllocator ring;
        GpuDirectRingSlabConfig cfg; cfg.rank = 2; cfg.slot_tx_bytes = 1 << 20; cfg.slot_rx_bytes = 1 << 20; cfg.slot_aux_bytes = 1 << 16;
        if (!ring.allocate_ring_slab(cfg) || !ring.dev_state()) return 2;
        GpuDirectRingControl* hc = ring.control_host();
        GpuRingDevState h{};
        CK(cudaMemcpy(&h, ring.dev_state(), sizeof(h), cudaMemcpyDeviceToHost));
        const size_t n = 1 << 20;
        for (int dual = 0; dual < 2; ++dual) for (int fault = 0; fault < 2; ++fault) for (int round = 0; round < 6; ++round) {
            const uint64_t seq = h.initial_seq + 1 + round;
            const uint32_t sidx = ring_slot_index(seq, h.initial_seq);
            h.gpu_seq_counter = seq; h.fault_cached = 0; h.direct_mr_enabled = 1; h.rsbal_enabled = 1; h.rsbal_min_bytes = 1024;
            h.slot_op[sidx] = uint32_t(GpuDirectRingOp::ALLGATHER_BYTES_1HOP); h.slot_flags[sidx] = dual ? kRingFlagRsbalDualRail : kRingFlagNone;
            CK(cudaMemcpy(ring.dev_state(), &h, sizeof(h), cudaMemcpyHostToDevice));
            auto& slot = hc->slots[sidx];
            for (int k = 0; k < 3; ++k) for (int r = 0; r < 2; ++r) ring_host_store_release(&slot.peer_rx_flag[k][r].seq, seq - 1);
            ring_host_store_release_u32(&hc->fault, 0u);
            cudaEvent_t ev[3];
            for (int k = 0; k < 3; ++k) {
                CK(cudaEventCreate(&ev[k]));
                ds41_ring_wait_one_peer_kernel<<<1, 32, 0, hi>>>(ring.control_dev(), n, k, 40000000u, 0, ring.dev_state());
                CK(cudaEventRecord(ev[k], hi));
            }
            auto nap = [] { std::this_thread::sleep_for(std::chrono::milliseconds(3)); };
            auto done = [&](int k) { return cudaEventQuery(ev[k]) == cudaSuccess; };
            bool good = true;
            nap(); good &= !done(0);
            for (int r = 0; r < 2; ++r) ring_host_store_release(&slot.peer_rx_flag[2][r].seq, seq); // last peer first
            nap(); good &= !done(0);
            ring_host_store_release(&slot.peer_rx_flag[0][0].seq, seq);
            nap(); good &= done(0) == !dual && !done(1); // the second rail still owes its half
            ring_host_store_release(&slot.peer_rx_flag[0][1].seq, seq);
            nap(); good &= done(0) && !done(1);
            if (fault) ring_host_store_release_u32(&hc->fault, 1u);
            else for (int r = 0; r < 2; ++r) ring_host_store_release(&slot.peer_rx_flag[1][r].seq, seq);
            CK(cudaStreamSynchronize(hi));
            GpuRingDevState a{}; CK(cudaMemcpy(&a, ring.dev_state(), sizeof(a), cudaMemcpyDeviceToHost));
            good &= a.fault_cached == unsigned(fault);
            for (auto e : ev) CK(cudaEventDestroy(e));
            if (!good) { std::printf("FAIL per-peer wait dual=%d fault=%d round=%d\n", dual, fault, round); return 1; }
        }
        std::printf("PASS per-peer wait: 24 cases, late and out-of-order flags, fault latch\n");
    }
    if (!bench) return 0;

    state(0);
    cudaEvent_t e0, e1, e2;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&e2));
    // Interleaved narrow/wide pairs; a block counts only when no other process used the GPU.
    for (int bg = 0; bg < 3; ++bg) for (size_t n : {size_t(1760 * 528), size_t(1760 * 5376), size_t(2336 * 5376)}) for (int b : {8, 16}) {
        bool reported = false;
        for (int attempt = 0; attempt < 6 && !reported; ++attempt) {
            GpuMonitor gpu;
            std::vector<float> st[2], un[2], diff;
            for (int it = 0; it < 14; ++it) {
                float sum[2];
                for (int j = 0; j < 2; ++j) {
                    const int wide = j ^ (it & 1);
                    if (bg) {
                        busy_kernel<<<4096, 256, 0, lo>>>(big, big_n, sink, bg == 1 ? 40000 : 8000, bg == 2);
                        const auto t = std::chrono::steady_clock::now(); // let the busy grid take the SMs first
                        while (std::chrono::steady_clock::now() - t < std::chrono::microseconds(300)) {}
                    }
                    CK(cudaEventRecord(e0, hi)); stage(wide, n, b, hi); CK(cudaEventRecord(e1, hi));
                    unpack(wide, n, n, 0, 1, b, hi); CK(cudaEventRecord(e2, hi));
                    CK(cudaStreamSynchronize(hi)); CK(cudaStreamSynchronize(lo));
                    float x, y; CK(cudaEventElapsedTime(&x, e0, e1)); CK(cudaEventElapsedTime(&y, e1, e2));
                    sum[wide] = x + y;
                    if (it > 1) { st[wide].push_back(x); un[wide].push_back(y); }
                }
                if (it > 1) diff.push_back(sum[1] - sum[0]);
            }
            if (!gpu.clean()) { std::this_thread::sleep_for(std::chrono::seconds(2)); continue; }
            auto mid = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
            int wins = 0; for (float x : diff) wins += x < 0;
            std::printf("AB bg=%s %5.2f MB blocks=%2d  stage %.3f -> %.3f  unpack %.3f -> %.3f  diff %+.3f ms  wide faster %d/%zu\n",
                bg == 0 ? "idle" : bg == 1 ? "fma " : "dram", n / 1e6, b, mid(st[0]), mid(st[1]), mid(un[0]), mid(un[1]), mid(diff), wins, diff.size());
            reported = true;
        }
        if (!reported) std::printf("AB bg=%d %.2f MB blocks=%d NO CLEAN SAMPLE\n", bg, n / 1e6, b);
        std::fflush(stdout);
    }
    return 0;
}
