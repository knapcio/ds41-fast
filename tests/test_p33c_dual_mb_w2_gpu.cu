// nvcc -std=c++17 -O3 -arch=sm_121a -Iinclude tests/test_p33c_dual_mb_w2_gpu.cu -o build/test_p33c_dual_mb_w2_gpu
// Single GB10. Real GPU reserve/signal/wait with loopback completions.
// No NIC required. Times include the FP32 combine and output placement.
#include "w2_gpu_fixture.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_prefill_w2_dual_mb_plan.hpp"
#include "ds41_prefill_w1w3_tiled.cuh"
#include <array>
#include <chrono>
#include <thread>

namespace ds41::runtime {
#include "ds41_prefill_w2_dual_mb.cuh"
#include "ds41_prefill_csr_scan_ab.cuh"
}

namespace {
using namespace ds41::runtime;
namespace p24d = ds41::prefill_w1w3_p24d;
namespace dual = ds41::prefill_dual_mb;
namespace ring = ds41::comm;

template<class T>
struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t count) {
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
        CHECK_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CHECK_CUDA(cudaFree(p)); }
};

__global__ void fill_bytes(uint8_t* ptr, size_t count, unsigned mask, unsigned base) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned h = unsigned(i) * 2654435761u;
    h = (h ^ (h >> 16)) * 0x7feb352du;
    ptr[i] = uint8_t(base + ((h ^ (h >> 15)) & mask));
}

// Use the logical token and slot as keys so token 0 receives the same
// activation even when its pair index changes with shape and routing.
__global__ void fill_activations(uint8_t* x, uint8_t* scales, const int32_t* tok, const uint8_t* slot, int period) {
    const int row = blockIdx.x;
    unsigned key = ((tok[row] % period) * 6u + slot[row]) * 2654435761u;
    for (int k = threadIdx.x; k < 576; k += blockDim.x) {
        unsigned h = (key + 1u + k) * 0x7feb352du;
        x[row * 576 + k] = uint8_t((h ^ (h >> 16)) & 0xbfu);
        if (k < 18) scales[row * 18 + k] = uint8_t(124u + ((h >> 16) & 7u));
    }
}

__global__ void complete_loopback(ring::GpuDirectRingControl* ctrl, ring::GpuRingDevState* ds,
                                  uint64_t expected, int* errors) {
    const unsigned idx = ring::ring_slot_index(expected, ds->initial_seq);
    auto& s = ctrl->slots[idx];
    if (s.gpu_ready_seq != expected || ds->gpu_seq_counter != expected || ds->fault_cached)
        atomicAdd(errors, 1);
    s.send_done_seq = expected;
    for (int peer = 0; peer < 3; ++peer) s.peer_rx_flag[peer][0].seq = expected;
}

// Independently invert the quarter layout. Compare every bit on both the
// local and all three peer paths, including padding before slot reuse.
__global__ void verify_band(float* reference, bool save, const float* local,
                            const ring::GpuRingDevState* ds, int desc, int col,
                            int first, int m, int split, int width, int q, int* errors) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4 * q * width) return;
    const int row = idx / width, owner = row / q, r = row % q;
    const int peer = (owner ^ int(ds->self_rank)) - 1;
    const float* src = peer < 0 ? local : ds->direct_tx_slot[static_cast<uint32_t>(desc) % ring::kGpuDirectRingSlots].tx_base + peer * q * width;
    const float v = src[idx % (q * width)];
    const int token = !split ? owner * q + r :
        (r < split / 4 ? owner * (split / 4) + r : split + owner * (q - split / 4) + r - split / 4);
    if (token >= m) {
        if (__float_as_uint(v) != 0u) atomicAdd(errors, 1);
    } else {
        if (__float_as_uint(v) == 0xffffffffu) atomicAdd(errors, 1);
        float& ref = reference[(first + token) * kH + col + idx % width];
        if (save) ref = v;
        else if (__float_as_uint(v) != __float_as_uint(ref)) atomicAdd(errors, 1);
    }
}

__global__ void verify_staged(const float* reference, const float* band, int m, int col, int width, int* errors) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m * width && __float_as_uint(band[i]) !=
            __float_as_uint(reference[(i / width) * kH + col + i % width])) atomicAdd(errors, 1);
}

template<class Kernel>
void report_resources(const char* name, Kernel fn) {
    CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    cudaFuncAttributes a{};
    int active = 0;
    CHECK_CUDA(cudaFuncGetAttributes(&a, fn));
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, 512, 65536));
    std::printf("%s regs/thread=%d local_bytes/thread=%zu static_smem=%zu dynamic_smem=65536 CTAs/SM=%d\n",
                name, a.numRegs, a.localSizeBytes, a.sharedSizeBytes, active);
    CHECK_TRUE(active >= 1, "P24A occupancy");
}

void watchdog(cudaEvent_t done) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (true) {
        const auto status = cudaEventQuery(done);
        if (status != cudaErrorNotReady) {
            CHECK_CUDA(status);
            return;
        }
        if (std::chrono::steady_clock::now() > deadline) {
            std::fprintf(stderr, "W2 stream timeout\n");
            std::_Exit(2);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

struct Harness {
    static constexpr int M = 16384;
    Buffer<uint8_t> x{M * 6 * kI}, sc{M * 6 * 18};
    Buffer<float> shared{M * kH}, ref{M * kH}, out{M * kH}, scratch{M * 1024};
    Buffer<float> tx{ring::kGpuDirectRingSlots * ring::kRingSlotTxBytes / sizeof(float)};
    Buffer<uint32_t> tickets{M * 4}, counters{64};
    Buffer<int> errors{1};
    Buffer<ring::GpuDirectRingControl> ctrl{1};
    Buffer<ring::GpuRingDevState> ds{1};
    cudaStream_t compute{}, comm{};
    cudaEvent_t credit[2]{}, ready[2]{}, start{}, stop{};
    // Separate diagnostic samples. No per-band timing events in the speed gate.
    cudaEvent_t spans[20][3]{};
    DualW2Weights weights{};
    bool speed_ok = true;
    int sm = 0;
    uint64_t seq = 0;
    std::vector<float> first_row;

    Harness() {
        cudaDeviceProp prop{};
        CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
        CHECK_TRUE(prop.major == 12 && prop.minor == 1, "GB10 sm_121a required");
        sm = prop.multiProcessorCount;
        CHECK_CUDA(cudaFuncSetAttribute(rt_dual_mb_w2_pairs, cudaFuncAttributeMaxDynamicSharedMemorySize, dual::kSmem));
        report_resources("split", rt_prefill_moe_w2_p24a_kernel<true, false>);
        report_resources("dual cyclic", rt_prefill_moe_w2_p24a_kernel<true, false, true>);
        report_resources("dual cyclic keep", rt_prefill_moe_w2_p24a_kernel<false, false, true>);
        report_resources("dual N256", rt_prefill_moe_w2_p24a_kernel<true, false, true, true>);
        report_resources("dual N256 keep", rt_prefill_moe_w2_p24a_kernel<false, false, true, true>);
        std::printf("%s, %d SMs, P24A-DualMB %d CTAs x 512 threads, K=576\n", prop.name, sm, sm - 2);
        CHECK_CUDA(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
        CHECK_CUDA(cudaStreamCreateWithFlags(&comm, cudaStreamNonBlocking));
        for (auto& span : spans) for (auto& event : span) CHECK_CUDA(cudaEventCreate(&event));
        CHECK_CUDA(cudaEventCreate(&start));
        CHECK_CUDA(cudaEventCreate(&stop));
        for (int i = 0; i < 2; ++i) {
            CHECK_CUDA(cudaEventCreateWithFlags(credit + i, cudaEventDisableTiming));
            CHECK_CUDA(cudaEventCreateWithFlags(ready + i, cudaEventDisableTiming));
        }
        // Finite FP32 addends with varied low bits.
        fill_bytes<<<M * kH * 4 / 256, 256>>>(reinterpret_cast<uint8_t*>(shared.p), M * kH * 4, 7, 57);
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    ~Harness() {
        for (int i = 0; i < 2; ++i) {
            CHECK_CUDA(cudaEventDestroy(credit[i]));
            CHECK_CUDA(cudaEventDestroy(ready[i]));
        }
        for (auto& span : spans) for (auto event : span) CHECK_CUDA(cudaEventDestroy(event));
        CHECK_CUDA(cudaEventDestroy(start));
        CHECK_CUDA(cudaEventDestroy(stop));
        CHECK_CUDA(cudaStreamDestroy(compute));
        CHECK_CUDA(cudaStreamDestroy(comm));
    }

    void reset(int rank) {
        seq = 17;
        ring::GpuDirectRingControl c{};
        ring::GpuRingDevState d{};
        d.initial_seq = c.initial_seq = d.gpu_seq_counter = seq;
        d.self_rank = c.self_rank = rank;
        d.direct_mr_enabled = c.direct_mr_enabled = 1;
        for (uint32_t j = 0u; j < ring::kGpuDirectRingSlots; ++j) {
            d.tx_buf[j] = reinterpret_cast<uint8_t*>(tx.p) + j * ring::kRingSlotTxBytes;
            c.slots[j].send_done_seq = seq;
        }
        CHECK_CUDA(cudaMemcpy(ctrl.p, &c, sizeof(c), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ds.p, &d, sizeof(d), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(errors.p, 0, sizeof(int)));
        CHECK_CUDA(cudaMemset(tickets.p, 0, M * 4 * sizeof(uint32_t)));
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    void test(int ma, int mb, bool skew, int rank, bool use_shared) {
        // Independent P24A tile lists over exactly the same partitioned input.
        const bool twins = ma == mb;
        RoutingData a = build_routing(ma, skew, 123), b = build_routing(mb, skew, twins ? 123 : 456, ma);
        if (twins && use_shared) {
            CHECK_CUDA(cudaMemcpy(shared.p + ma * kH, shared.p, ma * kH * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        std::vector<int32_t> rows;
        std::vector<uint8_t> slots;
        int only_a = 0, only_b = 0;
        for (int e = 0; e < kE; ++e) {
            const bool has_a = a.expert_offs[e] < a.expert_ends[e];
            const bool has_b = b.expert_offs[e] < b.expert_ends[e];
            only_a += has_a && !has_b;
            only_b += has_b && !has_a;
            for (auto* r : {&a, &b}) {
                int lo = r->expert_offs[e], hi = r->expert_ends[e];
                r->expert_offs[e] = int(rows.size());
                rows.insert(rows.end(), r->expert_rows.begin() + lo, r->expert_rows.begin() + hi);
                slots.insert(slots.end(), r->pair_slot.begin() + lo, r->pair_slot.begin() + hi);
                r->expert_ends[e] = int(rows.size());
            }
        }
        if (ma == 131) CHECK_TRUE(only_a && only_b, "missing empty-half coverage");
        a.expert_offs[kE] = b.expert_offs[kE] = int(rows.size());
        DevRouting da, db;
        da.upload(a);
        db.upload(b);
        Buffer<int32_t> tokens(rows);
        Buffer<uint8_t> ids(slots);
        fill_activations<<<rows.size(), 256>>>(x.p, sc.p, tokens.p, ids.p, twins ? ma : ma + mb);
        reset(rank);
        // Run production compaction and joint tiling. The two independent
        // lists used by the baseline keep their original, uncompressed IDs.
        std::vector<int32_t> ha(kP16aCsrBlocks * kE), hb(ha.size());
        for (int e = 0; e < kE; ++e) {
            for (int j = a.expert_offs[e]; j < a.expert_ends[e]; ++j)
                ++ha[(j % kP16aCsrBlocks) * kE + e];
            for (int j = b.expert_offs[e]; j < b.expert_ends[e]; ++j)
                ++hb[(j % kP16aCsrBlocks) * kE + e];
        }
        Buffer<int32_t> ca(ha), cb(hb), active(kE), starts(kE + 1), mids(kE + 1), na(1);
        Buffer<int32_t> ei(4096), mo(4096), nt(1);
        CHECK_CUDA(cudaMemset(counters.p, 0xff, 32 * sizeof(uint32_t)));
        const int cap = p24d::compute_max_work_items(ma + mb, kI);
        Buffer<p24d::P24dWorkItem> items(cap);
        Buffer<int32_t> nwork(1);
        const p24d::CsrWork96 work{items.p, nwork.p, 3, cap, skew};
        rt_moe_pack_csr_scan_ab_kernel<<<1, kE>>>(ca.p, cb.p, active.p, starts.p, mids.p, na.p,
                                                  128, 4096, ei.p, mo.p, nt.p, counters.p, work);
        CHECK_CUDA(cudaGetLastError());
        int joint_tiles = 0;
        CHECK_CUDA(cudaMemcpy(&joint_tiles, nt.p, sizeof(int), cudaMemcpyDeviceToHost));
        CHECK_TRUE(joint_tiles > 0 && joint_tiles <= a.n_tiles + b.n_tiles, "joint tile count");
        auto read = [](const Buffer<int32_t>& data, int n) {
            std::vector<int32_t> v(n);
            CHECK_CUDA(cudaMemcpy(v.data(), data.p, n * sizeof(int32_t), cudaMemcpyDeviceToHost));
            return v;
        };
        const auto first = read(starts, kE + 1), mid = read(mids, kE + 1), experts = read(active, kE);
        const auto tile_id = read(ei, joint_tiles), tile_row = read(mo, joint_tiles);
        const auto cursor_a = read(ca, int(ha.size())), cursor_b = read(cb, int(hb.size()));
        int compact = 0, tile = 0;
        for (int e = 0; e < kE; ++e) {
            int start_a = a.expert_offs[e], start_b = b.expert_offs[e];
            for (int blk = 0; blk < kP16aCsrBlocks; ++blk) {
                const int idx = blk * kE + e;
                CHECK_TRUE(cursor_a[idx] == start_a && cursor_b[idx] == start_b, "CSR scatter cursors");
                start_a += ha[idx];
                start_b += hb[idx];
            }
            const int count = b.expert_ends[e] - a.expert_offs[e];
            if (!count) continue;
            CHECK_TRUE(experts[compact] == e && first[compact] == a.expert_offs[e] &&
                       mid[compact] == b.expert_offs[e], "CSR compaction");
            for (int j = 0; j < count; j += 128) {
                CHECK_TRUE(tile < joint_tiles && tile_id[tile] == compact && tile_row[tile] == j,
                           "P24A expert order");
                ++tile;
            }
            ++compact;
        }
        CHECK_TRUE(read(na, 1)[0] == compact && tile == joint_tiles, "CSR counts");
        for (int e = compact; e <= kE; ++e)
            CHECK_TRUE(first[e] == int(rows.size()) && mid[e] == first[e], "CSR padded sentinel");
        std::vector<p24d::P24dWorkItem> expected(cap), got(cap);
        const int count = p24d::build_work_96(first.data(), compact, 3, cap, skew, expected.data());
        CHECK_TRUE(read(nwork, 1)[0] == count, "P24D count");
        CHECK_CUDA(cudaMemcpy(got.data(), items.p, count * sizeof(got[0]), cudaMemcpyDeviceToHost));
        CHECK_TRUE(!std::memcmp(expected.data(), got.data(), count * sizeof(got[0])), "P24D fused table");
        uint32_t cleared[32];
        CHECK_CUDA(cudaMemcpy(cleared, counters.p, sizeof(cleared), cudaMemcpyDeviceToHost));
        for (auto v : cleared) CHECK_TRUE(v == 0, "CSR counter reset");
        const DualW2Input in{x.p, sc.p, tokens.p, ids.p};
        const auto split = dual::plan(ma, mb, ring::kRingSlotRxBytes, true, 10);
        const auto both = dual::plan(ma, mb, ring::kRingSlotRxBytes, true);
        const auto native = dual::plan_p24a(ma, mb, ring::kRingSlotRxBytes);
        const auto old = dual::plan_p24a(ma, mb, ring::kRingSlotRxBytes, 5);
        CHECK_TRUE(split.valid && both.valid && old.valid && old.bands == 5 &&
                   native.valid && native.bands == 10 && native.a.band_cols == 512, "invalid split plan");
        auto run = [&](const dual::Plan& p, bool baseline, bool verify, bool cyclic = false,
                       const char* diagnostic = nullptr) {
            int span_count = 0;
            if (verify) {
                // Poison both destinations so a missing store cannot pass on
                // the previous producer's output, including the second run.
                CHECK_CUDA(cudaMemsetAsync(tx.p, 0xff, 3 * ring::kRingSlotTxBytes, comm));
                CHECK_CUDA(cudaMemsetAsync(out.p, 0xff, p.local_elems * sizeof(float), comm));
            }
            CHECK_CUDA(cudaEventRecord(start, comm));
            CHECK_CUDA(cudaStreamWaitEvent(compute, start, 0));
            if (baseline || p.native_p24a) CHECK_CUDA(cudaMemsetAsync(counters.p, 0, 32 * sizeof(uint32_t), compute));
            // Baseline sweeps all of A before all of B. Dual publishes A0,B0,A1,B1,...
            auto index = [&](int i) { return baseline ? (i % p.bands) * 2 + i / p.bands : i; };
            auto reserve = [&](int j, uint64_t offset = 1) {
                const int i = index(j);
                const auto& w = p.wire(i);
                ring::ds41_ring_reserve_tx_slot_kernel<<<1, 32, 0, comm>>>(
                    ctrl.p, ds.p, i, w.q_elems, w.pad_zero_start_elem, w.pad_zero_count,
                    out.p + p.local_offset(i), 100000u, w.pad_rank_mask, offset);
                if (p.native_p24a && !p.is_b(i)) return true;
                CHECK_CUDA(cudaEventRecord(credit[p.native_p24a ? 0 : j % 2], comm));
                return true;
            };
            auto produce = [&](int j) {
                const int i = index(j);
                if (diagnostic) {
                    CHECK_TRUE(span_count < 20, "too many diagnostic samples");
                    CHECK_CUDA(cudaEventRecord(spans[span_count][0], compute));
                }
                CHECK_CUDA(cudaStreamWaitEvent(compute, credit[j % 2], 0));
                if (diagnostic) CHECK_CUDA(cudaEventRecord(spans[span_count][1], compute));
                if (baseline) {
                    const auto& w = p.wire(i);
                    const bool second = p.is_b(i);
                    const auto& route = second ? db : da;
                    const int first = second ? ma : 0;
                    const int offset = p.band(i) * w.band_cols;
                    rt_prefill_moe_w2_p24a_kernel<true, false><<<sm - 2, 512, 65536, compute>>>(
                        x.p, sc.p, tokens.p, ids.p, route.d_offs, route.d_act, route.d_tei, route.d_tmo,
                        route.d_nt, weights.fp4, weights.scale, weights.offsets,
                        use_shared ? shared.p + first * kH : nullptr, scratch.p, tickets.p,
                        out.p + p.local_offset(i), counters.p + j, kH, offset / 256, w.tiles_per_band,
                        w.band_cols, offset, false, w.tiles_per_band, ds.p, i, w.q_rows, 0, 0, 0,
                        route.d_ends, first, second ? mb : ma);
                    CHECK_CUDA(cudaGetLastError());
                } else if (p.native_p24a) {
                    CHECK_CUDA(launch_p24a_dual_mb(
                        p, i, ma, sm - 2, in, weights, starts.p, active.p, ei.p, mo.p, nt.p,
                        use_shared ? shared.p : nullptr, scratch.p, tickets.p, out.p, counters.p,
                        ds.p, use_shared, compute, cyclic));
                } else {
                    CHECK_CUDA(launch_dual_mb_w2(p, i, ma, mb, in, weights, da.d_offs, db.d_offs, da.d_act,
                                                use_shared ? shared.p : nullptr, scratch.p, out.p, ds.p, compute));
                }
                if (diagnostic) CHECK_CUDA(cudaEventRecord(spans[span_count++][2], compute));
                return true;
            };
            auto signal = [&](int j) {
                const int i = index(j);
                if (!p.native_p24a || !p.is_b(i)) {
                    CHECK_CUDA(cudaEventRecord(ready[j % 2], compute));
                    CHECK_CUDA(cudaStreamWaitEvent(comm, ready[j % 2], 0));
                }
                ring::ds41_ring_signal_ready_kernel<<<1, 1, 0, comm>>>(
                    ctrl.p, ring::GpuDirectRingOp::PREFILL_RS_F32_TO_BF16, p.wire(i).q_elems, 4,
                    ring::kRingFlagOutputBf16, ds.p, i);
                complete_loopback<<<1, 1, 0, comm>>>(ctrl.p, ds.p, ++seq, errors.p);
                return true;
            };
            auto reduce = [&](int j, uint64_t lag = 0) {
                const int i = index(j);
                const auto& w = p.wire(i);
                ring::ds41_ring_wait_ready_1thread_kernel<<<1, 32, 0, comm>>>(ctrl.p, w.q_elems, 100000u, lag, ds.p);
                if (verify) {
                    verify_band<<<(4 * w.q_elems + 255) / 256, 256, 0, comm>>>(
                        ref.p, baseline, out.p + p.local_offset(i), ds.p, i, p.band(i) * w.band_cols,
                        p.is_b(i) ? ma : 0, p.separate ? (p.is_b(i) ? mb : ma) : ma + mb,
                        w.split_m_a, w.band_cols, w.q_rows, errors.p);
                }
                return true;
            };
            const bool ok = p.native_p24a ? dual::run_p24a(p, reserve, produce, signal, reduce)
                                           : dual::run(p, reserve, produce, signal, reduce);
            CHECK_TRUE(ok, "schedule failed");
            CHECK_CUDA(cudaEventRecord(stop, comm));
            watchdog(stop);
            float ms = 0;
            CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
            int diffs = -1;
            CHECK_CUDA(cudaMemcpy(&diffs, errors.p, sizeof(int), cudaMemcpyDeviceToHost));
            CHECK_TRUE(diffs == 0, "FP32 bits / padding / ring mismatch");
            if (verify && p.native_p24a) {
                std::vector<uint32_t> state((ma + mb) * (p.a_cols / 256));
                CHECK_CUDA(cudaMemcpy(state.data(), tickets.p, state.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                for (auto v : state) CHECK_TRUE(v == 0u, "ticket left live");
            }
            if (diagnostic) {
                float wait = 0, producer = 0;
                for (int j = 0; j < span_count; ++j) {
                    float dt = 0;
                    CHECK_CUDA(cudaEventElapsedTime(&dt, spans[j][0], spans[j][1]));
                    wait += dt;
                    CHECK_CUDA(cudaEventElapsedTime(&dt, spans[j][1], spans[j][2]));
                    producer += dt;
                }
                std::printf("loopback diagnostic %s: %d producers %.3f ms, waits %.3f ms, wall %.3f ms\n",
                            diagnostic, span_count, producer, wait, ms);
            }
            return ms;
        };
        run(split, true, true);
        if (twins) {
            std::vector<float> twin_out((ma + mb) * kH);
            CHECK_CUDA(cudaMemcpy(twin_out.data(), ref.p, twin_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(twin_out.data(), twin_out.data() + ma * kH, ma * kH * sizeof(float)) == 0,
                       "BINV across halves");
        }
        if (use_shared && !skew) {
            std::vector<float> row(kH);
            CHECK_CUDA(cudaMemcpy(row.data(), ref.p, kH * sizeof(float), cudaMemcpyDeviceToHost));
            if (first_row.empty()) first_row = row;
            CHECK_TRUE(std::memcmp(first_row.data(), row.data(), kH * sizeof(float)) == 0, "BINV token 0");
        }
        if (ma + mb == 4111 || ma + mb == 8192) {
            // Same null-ring and q_rows=M layout as the Mode 1 fallback.
            const int m = ma + mb;
            const int group = ds41::prefill_p16b::w2_accumulator_tiles(m);
            const int width = group * 256;
            CHECK_CUDA(cudaMemsetAsync(counters.p, 0, 32 * sizeof(uint32_t), compute));
            for (int col = 0; col < kH; col += width) {
                CHECK_CUDA(cudaMemsetAsync(out.p, 0xff, size_t(m) * width * sizeof(float), compute));
                rt_prefill_moe_w2_p24a_kernel<true, false><<<sm - 2, 512, 65536, compute>>>(
                    x.p, sc.p, tokens.p, ids.p, starts.p, active.p, ei.p, mo.p, nt.p,
                    weights.fp4, weights.scale, weights.offsets, use_shared ? shared.p : nullptr,
                    scratch.p, tickets.p, out.p, counters.p + col / width, kH,
                    col / 256, group, width, col, false, group, nullptr, 0, m, 0, 0, 0, nullptr, 0, m);
                verify_staged<<<m * group, 256, 0, compute>>>(ref.p, out.p, m, col, width, errors.p);
            }
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaEventRecord(stop, compute));
            watchdog(stop);
            CHECK_TRUE(read(errors, 1)[0] == 0, "staged P24A bits");
        }
        run(old, false, true);
        if (native.independent_sweeps()) run(native, false, true, true);
        run(native, false, true);
        run(native, false, true);
        if (ma == 131) run(dual::plan_p24a(ma, mb, ring::kRingSlotRxBytes, 20), false, true);
        std::printf("P24A-DualMB rank %d A=%d B=%d skew=%d shared=%d tiles=%d->%d: 0 bit differences\n",
                    rank, ma, mb, skew, use_shared, a.n_tiles + b.n_tiles, joint_tiles);
        // Keep the older ticket-free producers available as regression checks.
        if (dual::enabled()) {
            run(both, false, true);
            run(both, false, true);
            if (ma % 4 == 0) run(dual::plan(ma, mb, ring::kRingSlotRxBytes, false), false, true);
        }
        if (ma == 9344 && mb == 7040 && rank == 0) {
            CHECK_TRUE(native.independent_sweeps(), "missing N256 fast path");
            run(split, true, false, false, "split");
            run(old, false, false, false, "5 cyclic");
            run(native, false, false, true, "10 cyclic");
            run(native, false, false, false, "10 N256");
            std::array<std::array<float, 9>, 4> timings{};
            // Rotate the order to distribute thermal and clock drift.
            for (int rep = 0; rep < 9; ++rep) {
                for (int j = 0; j < 4; ++j) {
                    const int variant = (j + rep) % 4;
                    const auto& plan = variant == 0 ? split : variant == 1 ? old : native;
                    timings[variant][rep] = run(plan, variant == 0, false, variant == 2);
                }
            }
            for (auto& sample : timings) std::sort(sample.begin(), sample.end());
            const float base = timings[0][4], candidate = timings[3][4];
            const bool pass = candidate < base && candidate <= 13.0f;
            speed_ok &= pass;
            std::printf("384 experts, %s, median of 9, loopback: 2x P24A (10+10) %.3f ms, "
                        "P34B (5 paired) %.3f ms, cyclic (10 paired) %.3f ms, "
                        "P35B (10 paired N256) %.3f ms, %.3fx, delta=%.3f ms/L, "
                        "beats_split=%d <=13ms=%d <=12.5ms=%d\n",
                        skew ? "skew" : "uniform", base, timings[1][4], timings[2][4],
                        candidate, base / candidate, base - candidate, candidate < base,
                        candidate <= 13.0f, candidate <= 12.5f);
        }
        da.destroy();
        db.destroy();
    }
};
} // namespace

int main() {
    Harness h;
    constexpr size_t bytes = size_t(kE) * kH * (kI / 2);
    Buffer<uint8_t> w(bytes);
    fill_bytes<<<bytes / 256, 256>>>(w.p, bytes, 255, 0);
    std::mt19937 rng(33);
    std::vector<uint8_t> raw, packed;
    std::vector<uint32_t> offsets;
    std::vector<size_t> bases;
    build_mixed_s2_modes(kE, raw, packed, offsets, bases, rng);
    Buffer<uint8_t> scales(packed);
    Buffer<uint32_t> off(offsets);
    std::vector<const uint8_t*> wp, sp;
    std::vector<const uint32_t*> op;
    for (int e = 0; e < kE; ++e) {
        wp.push_back(w.p + e * kH * (kI / 2));
        sp.push_back(scales.p + bases[e]);
        op.push_back(off.p + e * kH);
    }
    Buffer<const uint8_t*> dw(wp), ds(sp);
    Buffer<const uint32_t*> dso(op);
    h.weights = {dw.p, ds.p, dso.p};
    for (int rank = 0; rank < 4; ++rank) {
        h.test(131, 73, false, rank, true);
        h.test(9344, 6869, false, rank, true);
        h.test(9344, 7040, false, rank, true);
    }
    h.test(9344, 7040, true, 0, true);
    h.test(257, 257, false, 1, true);
    h.test(2048, 2114, false, 3, true);
    h.test(2048, 2063, false, 3, true);
    h.test(4096, 4096, true, 2, true);
    h.weights.offsets = nullptr;
    Buffer<uint8_t> plain(raw);
    for (int e = 0; e < kE; ++e) sp[e] = plain.p + e * kH * kKBlks;
    CHECK_CUDA(cudaMemcpy(ds.p, sp.data(), kE * sizeof(void*), cudaMemcpyHostToDevice));
    h.test(257, 129, false, 3, false);
    h.test(9344, 6869, false, 3, false);
    CHECK_TRUE(h.speed_ok, "P35B must beat split and reach <=13 ms on uniform and skew");
    return 0;
}
