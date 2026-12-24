// tests/bench_split_moe_decode_gpu.cu: time and bytes of the routed-expert stage of a decode step on one GB10, for the
//   two expert widths that stream from the SSD (1,152 columns with two ranks, 2,304 with one).
//
// 40 layers in one CUDA graph, each with its own distinct experts from a pool of compact resident slots that is far
// larger than the 24 MiB L2, so every weight comes from DRAM. No engine, no network, no drive: a doorbell whose
// `done_seq` is always ahead answers the kernels, and "cold" experts lie in staging slots that are already filled.
//
//   bench_split_moe_decode_gpu [--width 1152|2304] [--reps N] [--rows 2,3,4,5] [--experts 10,13,16,19] [--cold N]
//                              [--pool SLOTS] [--shared N] [--only TEXT]
//
// "stream N" is DS41_TP2_DECODE_STREAM=N. --pool 1 leaves the weights in the L2 and so shows the arithmetic alone.
//
// Every variant must give the output bytes of the first one. Exit code: 0 = same bytes, 1 = different, 2 = CUDA error.

#include "ds41_config.h"
#include "ds41_tp2_split_moe.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>
#include <ctime>

namespace sp  = ds41::tp2_split_moe;
namespace tp2 = ds41::tp2;

static void die(cudaError_t e, const char* what, int line) {
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), what, line);
    std::exit(2);
}
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) die(e_, #x, __LINE__); } while (0)

template <class T>
struct Dev {
    T* p = nullptr; size_t n = 0;
    explicit Dev(size_t n_) : n(n_) { CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    void up(const std::vector<T>& v) { CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> down() const { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};

constexpr int kH = 5120, kKbH = 160, kTopK = 6, kLayers = 40, kE = 384;

// The upper bound of the memory: the same weight tiles, read and thrown away.
static __global__ __launch_bounds__(128, 4) void read_floor_kernel(
    const uint8_t* const* slots, const int32_t* active_exp, const int32_t* d_n, size_t off, size_t bytes, uint32_t* ctr, uint32_t* sink
) {
    constexpr size_t kTile = 32768;
    const int n_tiles = static_cast<int>(bytes / kTile);
    uint32_t acc = 0;
    __shared__ int s_task;
    while (true) {
        if (threadIdx.x == 0) s_task = static_cast<int>(atomicAdd(ctr, 1u));
        __syncthreads();
        const int task = s_task;
        __syncthreads();
        if (task >= *d_n * n_tiles) break;
        const uint8_t* base = tp2::slot_ref_address(slots[active_exp[task / n_tiles]]) + off + (task % n_tiles) * kTile;
        const uint4* p = reinterpret_cast<const uint4*>(base) + threadIdx.x;
        #pragma unroll
        for (int i = 0; i < 16; ++i) { const uint4 v = __ldg(p + i * 128); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    }
    if (acc == 0x12345678u) *sink = acc;
}

static __global__ void wait_for_host_kernel(const uint32_t* go, uint32_t want) {
    while (tp2::abi_dev_ld_acquire_sys_u32(go) != want) __nanosleep(256);
}

static __global__ void see_fault_kernel(const uint32_t* fault, uint32_t* seen) {
    const uint32_t f = threadIdx.x == 0 ? *fault : 0u;
    if (threadIdx.x == 0 && f != 0u) atomicAdd(seen, 1u);
}

// The combine reads the fault word with an ordinary load. A fault that the host writes while the kernels are queued must
// reach every block of the next kernel, although the kernel before it has just read the old value on every SM.
static void check_fault_visibility(int sms) {
    uint32_t *fault, *go, *seen;
    CK(cudaHostAlloc(reinterpret_cast<void**>(&fault), 4096, cudaHostAllocDefault));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&go), 4096, cudaHostAllocDefault));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&seen), 4096, cudaHostAllocDefault));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    int missed = 0, early = 0;
    for (uint32_t r = 1; r <= 2000; ++r) {
        __atomic_store_n(fault, 0u, __ATOMIC_RELEASE);
        seen[0] = seen[1] = 0u;
        see_fault_kernel<<<sms * 8, 32, 0, st>>>(fault, seen);
        wait_for_host_kernel<<<1, 1, 0, st>>>(go, r);
        see_fault_kernel<<<sms * 8, 32, 0, st>>>(fault, seen + 1);
        while (cudaStreamQuery(st) != cudaErrorNotReady) {}
        timespec ts{0, 20000};
        nanosleep(&ts, nullptr);
        __atomic_store_n(fault, 2u, __ATOMIC_RELEASE);
        __atomic_store_n(go, r, __ATOMIC_RELEASE);
        CK(cudaStreamSynchronize(st));
        early += seen[0] != 0u;
        missed += seen[1] != static_cast<uint32_t>(sms * 8);
    }
    std::printf("fault visibility: 2000 rounds, %d with a block that missed the fault, %d early\n", missed, early);
    if (missed) { std::printf("FAIL: an ordinary load misses a fault\n"); std::exit(1); }
}

struct Csr { std::vector<int32_t> active, offs, rows; std::vector<uint8_t> slot; std::vector<float> rw; };

// `rows` rows with 6 experts each that touch exactly `u` distinct ones (or as many as they can). `shared` of them are in
// every row.
static Csr make_csr(int rows, int u, int shared, std::mt19937& rng) {
    u = std::max(kTopK, std::min(u, rows * kTopK));
    std::vector<int> ids(kE);
    for (int i = 0; i < kE; ++i) ids[i] = i;
    std::shuffle(ids.begin(), ids.end(), rng);
    ids.resize(u);
    std::vector<std::vector<int>> of(rows);
    int next = 0;
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; r > 0 && i < std::min(shared, kTopK - 1); ++i) of[r].push_back(of[0][i]);
        const int left = rows - r;
        const int fresh = std::min(kTopK, (u - next + left - 1) / left); // new experts of this row
        for (int i = 0; i < fresh && static_cast<int>(of[r].size()) < kTopK; ++i) {
            const int e = ids[next++];
            if (std::find(of[r].begin(), of[r].end(), e) == of[r].end()) of[r].push_back(e);
        }
        while (static_cast<int>(of[r].size()) < kTopK) {
            const int e = ids[rng() % static_cast<unsigned>(std::max(next, kTopK))];
            if (std::find(of[r].begin(), of[r].end(), e) == of[r].end()) { of[r].push_back(e); }
        }
        std::sort(of[r].begin(), of[r].end());
    }
    Csr c;
    std::sort(ids.begin(), ids.end());
    c.offs.push_back(0);
    for (int e : ids) {
        bool any = false;
        for (int r = 0; r < rows; ++r) {
            const auto it = std::find(of[r].begin(), of[r].end(), e);
            if (it == of[r].end()) continue;
            any = true;
            c.rows.push_back(r);
            c.slot.push_back(static_cast<uint8_t>(it - of[r].begin()));
            c.rw.push_back(0.125f + 0.05f * static_cast<float>(it - of[r].begin()));
        }
        if (any) { c.active.push_back(e); c.offs.push_back(static_cast<int32_t>(c.rows.size())); }
    }
    if (static_cast<int>(c.rows.size()) != rows * kTopK) { std::fprintf(stderr, "a row names an expert twice\n"); std::exit(2); }
    return c;
}

template <int kI>
static int run(int argc, char** argv) {
    constexpr tp2::CompactSlotLayout kSlot = tp2::compact_slot_layout(kI);
    constexpr size_t kRaw = kSlot.raw.slot_bytes;
    int reps = 15, cold = 0, shared = 0, pool = kI == 1152 ? 520 : 300;
    std::vector<int> rows_list = {2, 3, 4, 5}, u_list = {10, 13, 16, 19};
    std::string only;
    auto ints = [](const char* s) { std::vector<int> v; for (const char* p = s; *p;) { v.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } return v; };
    for (int i = 1; i + 1 < argc; ++i) {
        if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--pool")) pool = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--shared")) shared = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--cold")) cold = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--rows")) rows_list = ints(argv[++i]);
        else if (!std::strcmp(argv[i], "--experts")) u_list = ints(argv[++i]);
        else if (!std::strcmp(argv[i], "--only")) only = argv[++i];
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    const int sms = prop.multiProcessorCount;
    std::mt19937 rng(1214u);

    // Resident pool: eight different experts, packed on the host, copied to every slot. Real scales span 0 to 3 and one
    // row in about 2,300 is wider.
    constexpr int kKinds = 8;
    std::vector<uint8_t> raw(kRaw * kKinds), packed(kSlot.stride_bytes * kKinds + 128);
    uint8_t* const pk = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(packed.data()) + 127) & ~static_cast<uintptr_t>(127));
    for (size_t i = 0; i < raw.size(); i += 4) { const uint32_t v = rng(); std::memcpy(raw.data() + i, &v, 4); }
    for (int k = 0; k < kKinds; ++k) {
        uint8_t* const r = raw.data() + k * kRaw;
        for (uint32_t row = 0; row < kSlot.scale_rows(); ++row) {
            const tp2::SlotScaleRow at = tp2::locate_slot_scale_row(kSlot, row);
            const uint32_t span = rng() % 2300u == 0u ? 5u : 1u + rng() % 2u, base = 116u + rng() % 8u;
            for (uint32_t b = 0; b < at.blocks; ++b) r[at.raw + b] = static_cast<uint8_t>(base + rng() % (span + 1u));
        }
        if (!tp2::write_resident_slot(tp2::make_slot_ref(pk + k * kSlot.stride_bytes, true), r, kRaw,
                                      [](void* d, const void* s, size_t n) { std::memcpy(d, s, n); return true; })) {
            std::fprintf(stderr, "packing failed\n");
            return 2;
        }
    }
    Dev<uint8_t> d_pool(kSlot.stride_bytes * pool + 128);
    uint8_t* const pool_base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(d_pool.p) + 127) & ~static_cast<uintptr_t>(127));
    for (int s = 0; s < pool; ++s) {
        CK(cudaMemcpy(pool_base + s * kSlot.stride_bytes, pk + (s % kKinds) * kSlot.stride_bytes, kSlot.stride_bytes, cudaMemcpyHostToDevice));
    }
    uint8_t* h_stage = nullptr; // staging slots of cold experts
    constexpr int kStage = 32;
    CK(cudaHostAlloc(&h_stage, kStage * kRaw, cudaHostAllocMapped));
    for (int s = 0; s < kStage; ++s) std::memcpy(h_stage + s * kRaw, raw.data() + (s % kKinds) * kRaw, kRaw);

    sp::Tp2DoorbellAbi* db = nullptr;
    CK(cudaHostAlloc(&db, sizeof(*db), cudaHostAllocMapped));
    db->reset();
    db->done_seq = ~0ull >> 1;
    uint32_t* h_fault = nullptr;
    CK(cudaHostAlloc(&h_fault, 64, cudaHostAllocMapped));
    *h_fault = 0;
    const uint8_t** h_tables = nullptr; // hot_slot_ptrs and cold_staging_ptrs of every layer, host memory as in the engine
    CK(cudaHostAlloc(&h_tables, 2 * kLayers * kE * sizeof(uint8_t*), cudaHostAllocMapped));
    Dev<const uint8_t*> d_hot_act(kE), d_cold_act(kE);

    int bad = 0;
    for (size_t ri = 0; ri < rows_list.size(); ++ri) {
        const int M = rows_list[ri], U = u_list[std::min(ri, u_list.size() - 1)];
        // One CSR per layer, all in one device buffer each.
        const size_t np = static_cast<size_t>(M) * kTopK;
        Dev<int32_t> d_active(kLayers * kE), d_offs(kLayers * (kE + 1)), d_rows(kLayers * np), d_nact(kLayers);
        Dev<uint8_t> d_slot(kLayers * np);
        Dev<float>   d_rw(kLayers * np);
        std::vector<int32_t> h_active(d_active.n), h_offs(d_offs.n), h_rows(d_rows.n), h_n(kLayers);
        std::vector<uint8_t> h_slot(d_slot.n);
        std::vector<float>   h_rw(d_rw.n);
        std::memset(h_tables, 0, 2 * kLayers * kE * sizeof(uint8_t*));
        size_t experts = 0;
        int next_slot = 0;
        for (int l = 0; l < kLayers; ++l) {
            const Csr c = make_csr(M, U, shared, rng);
            h_n[l] = static_cast<int32_t>(c.active.size());
            experts += c.active.size();
            std::copy(c.active.begin(), c.active.end(), h_active.begin() + l * kE);
            std::copy(c.offs.begin(), c.offs.end(), h_offs.begin() + l * (kE + 1));
            std::copy(c.rows.begin(), c.rows.end(), h_rows.begin() + l * np);
            std::copy(c.slot.begin(), c.slot.end(), h_slot.begin() + l * np);
            std::copy(c.rw.begin(), c.rw.end(), h_rw.begin() + l * np);
            for (size_t i = 0; i < c.active.size(); ++i) {
                if (static_cast<int>(i) < cold) {
                    h_tables[(kLayers + l) * kE + c.active[i]] = h_stage + ((l * cold + i) % kStage) * kRaw;
                } else {
                    h_tables[l * kE + c.active[i]] = tp2::make_slot_ref(pool_base + (next_slot++ % pool) * kSlot.stride_bytes, true);
                }
            }
        }
        d_active.up(h_active); d_offs.up(h_offs); d_rows.up(h_rows); d_nact.up(h_n); d_slot.up(h_slot); d_rw.up(h_rw);

        Dev<uint8_t> d_x(static_cast<size_t>(M) * kH), d_xs(static_cast<size_t>(M) * kKbH);
        {
            std::vector<uint8_t> x(d_x.n), xs(d_xs.n);
            for (auto& v : x) v = static_cast<uint8_t>(rng() & 0xBFu);
            for (auto& v : xs) v = static_cast<uint8_t>(122u + rng() % 6u);
            d_x.up(x); d_xs.up(xs);
        }
        Dev<uint8_t>  d_act(np * kI), d_sc(np * (kI / 32));
        Dev<uint32_t> d_strip_ctrs(ds41::split_strips::kCounterWords);
        CK(cudaMemset(d_strip_ctrs.p, 0, d_strip_ctrs.n * sizeof(uint32_t)));
        Dev<float>    d_part(np * kH), d_shared(static_cast<size_t>(M) * kH), d_out(static_cast<size_t>(kLayers) * M * kH);
        Dev<int32_t>  d_hot_ei(kE), d_cold_ei(kE), d_cold_eids(kE), d_nhot(1), d_ncold(1), d_nmiss(1);
        Dev<uint32_t> d_wait(1), d_ctrs(16), d_promo(sp::kTp2PromoCtrWords), d_sink(1);
        Dev<uint64_t> d_seq(1), d_step(1);
        {
            std::vector<float> s(d_shared.n);
            for (size_t i = 0; i < s.size(); ++i) s[i] = 0.001f * static_cast<float>(i % 977);
            d_shared.up(s);
        }

        struct Arm { std::string name; std::function<void(int, cudaStream_t)> layer; bool compare; };
        std::vector<Arm> arms;
        auto csr_of = [&](int l, cudaStream_t st) {
            CK(sp::launch_tp2_split_hot_cold_csr(
                d_active.p + l * kE, d_offs.p + l * (kE + 1), d_rows.p + l * np, d_slot.p + l * np, d_nact.p + l,
                h_tables + l * kE, h_tables + (kLayers + l) * kE, d_hot_ei.p, d_cold_ei.p, d_cold_eids.p,
                d_nhot.p, d_ncold.p, d_nmiss.p, d_wait.p, nullptr, d_ctrs.p, db, d_seq.p, M, static_cast<uint32_t>(l),
                tp2::kTp2PhaseDecodeSplit, 0u, 1ull, true, st, h_fault, tp2::kTp2DoorbellFlagRoleMajorSplit, 200000000u,
                d_hot_act.p, d_step.p, nullptr, 0.0f, d_strip_ctrs.p));
        };
        auto combine = [&](int l, cudaStream_t st) {
            CK(sp::launch_tp2_canonical_combine_f32(d_shared.p, d_part.p, d_out.p + static_cast<size_t>(l) * M * kH, M, kH, st, true, h_fault));
        };
        auto w13 = [&](int l, cudaStream_t st) {
            sp::rt_tp2_split_w1w3_kernel<true, false, true><<<sms * 4, 128, 0, st>>>(
                d_x.p, d_xs.p, d_rows.p + l * np, d_rw.p + l * np, d_offs.p + l * (kE + 1), d_active.p + l * kE, d_hot_ei.p, d_nhot.p,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_hot_act.p, d_act.p, d_sc.p, kH, kI, d_ctrs.p, h_fault,
                sp::make_offload_blob_offsets(kI, kH));
            CK(cudaPeekAtLastError());
        };
        auto phase_a = [&](int l, cudaStream_t st, bool stream) {
            CK(sp::launch_tp2_decode_phase_a_hot_slots(
                d_x.p, d_xs.p, d_rows.p + l * np, d_rw.p + l * np, d_slot.p + l * np, d_offs.p + l * (kE + 1), d_active.p + l * kE,
                d_hot_ei.p, d_nhot.p, d_hot_act.p, d_act.p, d_sc.p, d_part.p, d_ctrs.p, M, kH, kI, sms, st, true, false, h_fault, stream, d_strip_ctrs.p));
        };
        auto phase_b = [&](int l, cudaStream_t st, bool stream) {
            CK(sp::launch_tp2_decode_phase_b_cold_pipelined(
                d_x.p, d_xs.p, d_rows.p + l * np, d_rw.p + l * np, d_slot.p + l * np, d_offs.p + l * (kE + 1), d_active.p + l * kE,
                d_cold_ei.p, d_ncold.p, h_tables + (kLayers + l) * kE, d_act.p, d_sc.p, d_part.p, d_ctrs.p, db, d_seq.p, d_wait.p,
                h_fault, M, kH, kI, sms, st, 200000000u, nullptr, d_cold_eids.p, d_cold_act.p, sp::Tp2EarlyPromote{}, stream));
        };
        auto promote = [&](int l, cudaStream_t st) {
            CK(sp::launch_tp2_promote_staging_to_resident(
                db, d_seq.p, d_wait.p, h_fault, h_tables + l * kE, h_tables + (kLayers + l) * kE, d_promo.p, static_cast<uint32_t>(l), st, kRaw, 16,
                nullptr, nullptr, d_cold_eids.p, d_ncold.p, d_act.p, np * kI, d_sc.p, np * (kI / 32), false));
        };
        auto rd = [&](int l, cudaStream_t st, size_t off, size_t bytes) {
            read_floor_kernel<<<sms * 4, 128, 0, st>>>(d_hot_act.p, d_active.p + l * kE, d_nact.p + l, off, bytes, d_ctrs.p, d_sink.p);
            CK(cudaPeekAtLastError());
        };
        const size_t w1b = kSlot.raw.w1_bytes;
        for (int lv : {0, 1}) {
            const std::string n = " stream " + std::to_string(lv);
            arms.push_back({"stage" + n, [&, lv](int l, cudaStream_t st) { csr_of(l, st); phase_a(l, st, lv); phase_b(l, st, lv); combine(l, st); if (!cold) promote(l, st); }, true});
        }
        for (int lv : {0, 1}) {
            const std::string n = " stream " + std::to_string(lv);
            arms.push_back({"csr+W13+W2" + n, [&, lv](int l, cudaStream_t st) { csr_of(l, st); phase_a(l, st, lv); }, false});
        }
        arms.push_back({"csr", [&](int l, cudaStream_t st) { csr_of(l, st); }, false});
        arms.push_back({"csr+W13", [&](int l, cudaStream_t st) { csr_of(l, st); w13(l, st); }, false});
        if (!cold) arms.push_back({"csr+read W13", [&](int l, cudaStream_t st) { csr_of(l, st); rd(l, st, 0, 2 * w1b); }, false});
        if (!cold) arms.push_back({"csr+read all", [&](int l, cudaStream_t st) { csr_of(l, st); rd(l, st, 0, 3 * w1b); }, false});
        arms.push_back({"csr+B+combine", [&](int l, cudaStream_t st) { csr_of(l, st); phase_b(l, st, 0); combine(l, st); }, false});
        cudaStream_t st;
        CK(cudaStreamCreate(&st));
        std::vector<cudaGraphExec_t> exec(arms.size());
        for (size_t a = 0; a < arms.size(); ++a) {
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            for (int l = 0; l < kLayers; ++l) arms[a].layer(l, st);
            cudaGraph_t g;
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&exec[a], g, nullptr, nullptr, 0ull));
            CK(cudaGraphDestroy(g));
        }
        std::vector<std::vector<double>> t(arms.size());
        std::vector<float> ref;
        for (int r = 0; r < reps + 2; ++r) {
            for (size_t a = 0; a < arms.size(); ++a) {
                if (!only.empty() && arms[a].name.find(only) == std::string::npos && a != 0) continue;
                if (r == 0 && arms[a].compare) CK(cudaMemset(d_out.p, 0xFF, d_out.n * sizeof(float)));
                CK(cudaDeviceSynchronize());
                const auto t0 = std::chrono::steady_clock::now();
                CK(cudaGraphLaunch(exec[a], st));
                CK(cudaStreamSynchronize(st));
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (r >= 2) t[a].push_back(us);
                if (r == 0 && arms[a].compare) {
                    const std::vector<float> out = d_out.down();
                    if (ref.empty()) {
                        ref = out;
                        size_t live = 0;
                        for (float v : ref) live += v == v && v != 0.0f;
                        if (live < ref.size() * 9 / 10) { std::printf("REFERENCE IS EMPTY: %zu of %zu\n", live, ref.size()); bad = 1; }
                    } else if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                        std::printf("BYTES DIFFER: %s at M=%d\n", arms[a].name.c_str(), M);
                        bad = 1;
                    }
                }
            }
        }
        if (*h_fault != 0) { std::printf("FAULT %u\n", *h_fault); bad = 1; }
        const double mb = static_cast<double>(experts) * 3.0 * kSlot.raw.w1_bytes * 1e-6;
        std::printf("width=%d rows=%d experts/layer=%.1f cold=%d weights=%.0f MB, at 235 GB/s %.0f us\n", kI, M,
                    static_cast<double>(experts) / kLayers, cold, mb, mb / 235e3 * 1e6);
        for (size_t a = 0; a < arms.size(); ++a) {
            if (t[a].empty()) continue;
            std::sort(t[a].begin(), t[a].end());
            std::printf("  %-18s min %8.0f  median %8.0f us\n", arms[a].name.c_str(), t[a][0], t[a][t[a].size() / 2]);
        }
        std::fflush(stdout);
        for (auto& e : exec) CK(cudaGraphExecDestroy(e));
        CK(cudaStreamDestroy(st));
    }
    std::printf(bad ? "FAIL\n" : "PASS: all variants give the same bytes\n");
    return bad;
}

int main(int argc, char** argv) {
    int width = 1152;
    for (int i = 1; i + 1 < argc; ++i) if (!std::strcmp(argv[i], "--width")) width = std::atoi(argv[i + 1]);
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    check_fault_visibility(sms);
    return width == 2304 ? run<2304>(argc, argv) : run<1152>(argc, argv);
}
