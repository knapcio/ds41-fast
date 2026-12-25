// tests/bench_split_moe_decode_gpu.cu: time and bytes of the routed-expert stage of a decode step on one GB10, for the
//   two expert widths that stream from the SSD (1,152 columns with two ranks, 2,304 with one).
//
// 40 layers in one CUDA graph, each with its own distinct experts from a pool of compact resident slots that is far
// larger than the 24 MiB L2, so every weight comes from DRAM. No engine, no network, no drive: a doorbell whose
// `done_seq` is always ahead answers the kernels, and "cold" experts lie in staging slots that are already filled.
//
//   bench_split_moe_decode_gpu [--width 1152|2304] [--reps N] [--rows 2,3,4,5] [--experts 10,13,16,19] [--cold N]
//                              [--pool SLOTS] [--shared N] [--only TEXT] [--miss LAYERS] [--drive W13_US,W2_US] [--eager 1] [--side 1|2] [--pieces 5,13]
//                              [--mix STEPS]
//
// "stream N" is DS41_TP2_DECODE_STREAM=N. --pool 1 leaves the weights in the L2 and so shows the arithmetic alone.
// "pieces N" runs the same rows in passes of at most N rows: a row must not depend on how many others run beside it.
// --cold N: N experts of a layer are not resident, in --miss of the 40 layers (default all). With --drive they are not
// staged either: a host thread plays the proxy. It puts W1 and W3 into the staging slots, and W2 later, at the given times
// after the request, and has every expert promoted. A kernel that does not wait for them reads the bytes of another expert.
// "one stream": hot launches, then the cold ones. "two streams": side by side (DS41_TP2_COLD_BESIDE). --eager 1: without
// a graph. "all three": two streams together with DS41_TP2_PROMO_STREAM and DS41_TP2_COMBINE_TX, its time has one more
// copy. --side 2: in front of the split the W1 and W3 of the shared expert with the router, then its W2 on a third
// stream beside the top-6 CSR, the split and the experts, as in the engine. --side 1: all of it beside the split. In both
// cases it is part of the output. "doorbell first" (--side 2): the router alone in front of the split, the whole shared
// expert behind it (DS41_OFFLOAD_DOORBELL_FIRST), also together with the two streams, with promotions that run on into
// the next layer, and with the direct send ("X7", again with one more copy). Above 32 rows these arms take the common grid, as the engine does.
//
// --mix N: then N steps, each with another row count and any of the X arms, on the scratch memory and counters that the
// step before has left. In the engine too the row counts share them: a step of 39 rows and the grid can stand between
// two steps of the other order.
//
// Every variant must give the output bytes of the first one, in every repetition. Exit code: 0 = same bytes, 1 = different, 2 = CUDA error.

#include "ds41_config.h"
#include "ds41_decode_fused.cuh"
#include "ds41_tp2_split_moe.cuh"
#include "ds41_tp3_rank2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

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
    std::vector<T> down(size_t k) const { std::vector<T> v(k); CK(cudaMemcpy(v.data(), p, k * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};

// Buffers that outlive one row count, for the graphs of --mix. `own`: the input of a row count. `same`: one for all of them.
struct Buffers {
    std::vector<std::shared_ptr<void>>           all;
    std::map<std::string, std::shared_ptr<void>> named;
    template <class T, class... A> T& make(A&&... a) { const auto b = std::make_shared<T>(std::forward<A>(a)...); all.push_back(b); return *b; }
    template <class T> Dev<T>& own(size_t n) { return make<Dev<T>>(n); }
    template <class T> Dev<T>& same(const char* name, size_t n) {
        auto& b = named[name];
        if (!b) b = std::make_shared<Dev<T>>(n);
        return *std::static_pointer_cast<Dev<T>>(b);
    }
};

constexpr int kH = 5120, kKbH = 160, kTopK = 6, kLayers = 40, kE = 384;

// X4: what the last combine put into the send buffer of the ring goes to where the other variants have their sum.
static __global__ void fetch_tx_kernel(const ds41::comm::GpuRingDevState* ds, float* out, size_t n) {
    const auto* tx = reinterpret_cast<const float*>(ds->tx_buf[ds41::comm::ring_slot_index(ds->gpu_seq_counter, ds->initial_seq)]);
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) out[i] = tx[i];
}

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

struct Csr { std::vector<int32_t> active, offs, rows; std::vector<uint8_t> slot; std::vector<float> rw; };

// The part of `c` that belongs to the rows m0 .. m0+m-1.
static Csr cut_csr(const Csr& c, int m0, int m) {
    Csr out;
    out.offs.push_back(0);
    for (size_t i = 0; i < c.active.size(); ++i) {
        for (int32_t p = c.offs[i]; p < c.offs[i + 1]; ++p) {
            if (c.rows[p] < m0 || c.rows[p] >= m0 + m) continue;
            out.rows.push_back(c.rows[p] - m0);
            out.slot.push_back(c.slot[p]);
            out.rw.push_back(c.rw[p]);
        }
        if (static_cast<int32_t>(out.rows.size()) == out.offs.back()) continue;
        out.active.push_back(c.active[i]);
        out.offs.push_back(static_cast<int32_t>(out.rows.size()));
    }
    return out;
}

// The rows m0 .. m0+m-1 of every layer as a pass of their own.
struct PassCsr {
    int m0, m;
    size_t np;
    Dev<int32_t> active, offs, rows, nact;
    Dev<uint8_t> slot;
    Dev<float>   rw;
    PassCsr(const std::vector<Csr>& layers, int m0_, int m_)
        : m0(m0_), m(m_), np(static_cast<size_t>(m_) * kTopK), active(kLayers * kE), offs(kLayers * (kE + 1)), rows(kLayers * np),
          nact(kLayers), slot(kLayers * np), rw(kLayers * np) {
        std::vector<int32_t> h_active(active.n), h_offs(offs.n), h_rows(rows.n), h_n(kLayers);
        std::vector<uint8_t> h_slot(slot.n);
        std::vector<float>   h_rw(rw.n);
        for (int l = 0; l < kLayers; ++l) {
            const Csr c = cut_csr(layers[l], m0, m);
            h_n[l] = static_cast<int32_t>(c.active.size());
            std::copy(c.active.begin(), c.active.end(), h_active.begin() + l * kE);
            std::copy(c.offs.begin(), c.offs.end(), h_offs.begin() + l * (kE + 1));
            std::copy(c.rows.begin(), c.rows.end(), h_rows.begin() + l * np);
            std::copy(c.slot.begin(), c.slot.end(), h_slot.begin() + l * np);
            std::copy(c.rw.begin(), c.rw.end(), h_rw.begin() + l * np);
        }
        active.up(h_active); offs.up(h_offs); rows.up(h_rows); nact.up(h_n); slot.up(h_slot); rw.up(h_rw);
    }
};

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
    int reps = 15, cold = 0, shared = 0, miss = kLayers, w13_us = -1, w2_us = 0, eager = 0, beside = 0, mix = 0, pool = kI == 1152 ? 520 : 300;
    std::vector<int> rows_list = {2, 3, 4, 5}, u_list = {10, 13, 16, 19}, pieces = {5, 13};
    std::string only;
    auto ints = [](const char* s) { std::vector<int> v; for (const char* p = s; *p;) { v.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } return v; };
    for (int i = 1; i + 1 < argc; ++i) {
        if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--pool")) pool = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--shared")) shared = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--cold")) cold = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--rows")) rows_list = ints(argv[++i]);
        else if (!std::strcmp(argv[i], "--experts")) u_list = ints(argv[++i]);
        else if (!std::strcmp(argv[i], "--pieces")) pieces = ints(argv[++i]);
        else if (!std::strcmp(argv[i], "--only")) only = argv[++i];
        else if (!std::strcmp(argv[i], "--miss")) miss = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--side")) beside = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--mix")) mix = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--eager")) eager = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--drive")) { const auto v = ints(argv[++i]); w13_us = v.at(0); w2_us = v.at(1); }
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
    constexpr int kStage = kI == 1152 ? 160 : 80; // as many as the engine has: 64 of its own and the prefill banks
    // As in the experts files: compact blobs.
    constexpr size_t kBlob = kSlot.stride_bytes;
    CK(cudaHostAlloc(&h_stage, kStage * kBlob, cudaHostAllocMapped));
    for (int s = 0; s < kStage; ++s) std::memcpy(h_stage + s * kBlob, pk + (s % kKinds) * kBlob, kBlob);
    const bool drive = w13_us >= 0, early = drive && kI == 2304; // early promotion: the default with one rank
    constexpr int kVictims = 64; // resident slots that the promotions fill, as many as one layer can promote: a miss behind the first 64 has none
    Dev<uint8_t> d_victims((drive ? kVictims : 0) * kBlob + 128);
    uint8_t* const victims = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(d_victims.p) + 127) & ~static_cast<uintptr_t>(127));

    sp::Tp2DoorbellAbi* db = nullptr;
    CK(cudaHostAlloc(&db, sizeof(*db), cudaHostAllocMapped));
    db->reset();
    if (!drive) db->w13_done_seq = db->done_seq = ~0ull >> 1;
    uint32_t* h_fault = nullptr;
    CK(cudaHostAlloc(&h_fault, 64, cudaHostAllocMapped));
    *h_fault = 0;
    const uint8_t** h_tables = nullptr; // hot_slot_ptrs and cold_staging_ptrs of every layer, host memory as in the engine
    CK(cudaHostAlloc(&h_tables, 2 * kLayers * kE * sizeof(uint8_t*), cudaHostAllocMapped));
    Dev<const uint8_t*> d_hot_act(kE), d_cold_act(kE);
    Dev<sp::Tp2CombineState> d_snap(1);
    std::vector<const uint8_t*> tables0(2 * kLayers * kE); // the tables before a step: promotions change them

    // The proxy. `kind_of`: which of the eight experts a cold one is.
    const auto kind_of = [](uint32_t layer, int e) { return (static_cast<int>(layer) * 3 + e) % kKinds; };
    std::atomic<bool> stop{false};
    std::atomic<int>  served{0};
    std::vector<int>  victim_kind(kVictims, -1);
    std::thread proxy([&] {
        using clk = std::chrono::steady_clock;
        uint64_t seen = 0, last = 0;
        int      stage = 0, victim = 0;
        while (drive && !stop.load()) {
            if (seen >= __atomic_load_n(&db->req_seq, __ATOMIC_ACQUIRE)) continue;
            const auto t0 = clk::now();
            ++seen;
            const tp2::Tp2DoorbellSlot q = db->slots[seen & tp2::kTp2DoorbellRingMask];
            if (q.num_nvme_misses != 0) {
                while (__atomic_load_n(&db->promo_done_seq, __ATOMIC_ACQUIRE) < last && !stop.load()) {}
                std::vector<std::pair<int, int>> in; // staging slot, kind
                int spare = kStage - static_cast<int>(q.num_nvme_misses); // a place serves one expert of a layer
                for (int e = 0; e < kE; ++e) {
                    if (((q.cold_bm[e >> 6] >> (e & 63)) & 1u) == 0) continue;
                    const int k = kind_of(q.layer, e);
                    if (stage % kKinds == k && spare-- > 0) ++stage; // what is in the slot now is not the right expert
                    const int at = stage++ % kStage;
                    uint8_t* const src = tp2::make_slot_ref(h_stage + at * kBlob, true);
                    if (in.size() < static_cast<size_t>(kVictims)) {
                        const int v = victim++ % kVictims;
                        db->out_promotions[in.size()] = {q.layer, static_cast<uint16_t>(e), static_cast<int16_t>(at), v, -1, src,
                                                         tp2::make_slot_ref(victims + v * kBlob, true)};
                        victim_kind[v] = k;
                    }
                    in.push_back({at, k});
                    std::memset(h_stage + at * kBlob, 0x5A, 4096); // and W1 and W2 are visibly not there yet
                    std::memset(h_stage + at * kBlob + kSlot.off_w2, 0x5A, 4096);
                    __atomic_store_n(h_tables + (kLayers + q.layer) * kE + e, src, __ATOMIC_RELEASE);
                }
                db->out_num_promotions = static_cast<uint32_t>(std::min(in.size(), static_cast<size_t>(kVictims)));
                last = db->out_promo_seq = seen;
                if (early) db->early_promo_seq = seen;
                const auto land = [&](int us, size_t from, size_t to) {
                    for (const auto& [at, k] : in) std::memcpy(h_stage + at * kBlob + from, pk + k * kBlob + from, to - from);
                    while (clk::now() - t0 < std::chrono::microseconds(us)) {}
                };
                land(w13_us, 0, kSlot.off_w2);
                __atomic_store_n(&db->w13_done_seq, seen, __ATOMIC_SEQ_CST);
                land(w2_us, kSlot.off_w2, kBlob);
                ++served;
            }
            if (db->w13_done_seq < seen) __atomic_store_n(&db->w13_done_seq, seen, __ATOMIC_SEQ_CST);
            __atomic_store_n(&db->done_seq, seen, __ATOMIC_SEQ_CST);
        }
    });

    int bad = 0;
    const auto check_promoted = [&] { // the promoted slots hold the expert that the proxy named last
        CK(cudaDeviceSynchronize());
        for (int v = 0; v < kVictims && drive; ++v) {
            if (victim_kind[v] < 0) continue;
            std::vector<uint8_t> got(kBlob);
            CK(cudaMemcpy(got.data(), victims + v * kBlob, kBlob, cudaMemcpyDeviceToHost));
            if (std::memcmp(got.data(), pk + victim_kind[v] * kBlob, kBlob) != 0) { std::printf("PROMOTED SLOT %d DIFFERS\n", v); bad = 1; }
        }
        if (*h_fault != 0) { std::printf("FAULT %u\n", *h_fault); bad = 1; }
    };
    Buffers buf;
    struct Step { int M; std::string name; cudaGraphExec_t exec; std::shared_ptr<const std::vector<float>> ref; std::vector<const uint8_t*> tables; };
    std::vector<Step> steps;
    const size_t max_m = static_cast<size_t>(std::max(48, *std::max_element(rows_list.begin(), rows_list.end()))), max_np = max_m * kTopK;
    // The ring without a second rank: every send buffer is always free. One for all row counts, as in the engine.
    namespace ring = ds41::comm;
    ring::GpuDirectRingControl* ctrl = nullptr;
    float* tx_buf = nullptr;
    CK(cudaHostAlloc(&ctrl, sizeof(*ctrl), cudaHostAllocMapped));
    CK(cudaHostAlloc(&tx_buf, ring::kGpuDirectRingSlots * max_m * kH * sizeof(float), cudaHostAllocMapped));
    std::memset(static_cast<void*>(ctrl), 0, sizeof(*ctrl));
    ctrl->world_size = 2u;
    ctrl->num_slots  = ring::kGpuDirectRingSlots;
    ctrl->direct_mr_enabled = 1u;
    ring::GpuRingDevState h_ds{};
    h_ds.direct_mr_enabled = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < ring::kGpuDirectRingSlots; ++i) {
        ctrl->slots[i].send_done_seq = ~0ull >> 1;
        h_ds.tx_buf[i] = reinterpret_cast<uint8_t*>(tx_buf + static_cast<size_t>(i) * max_m * kH);
    }
    Dev<uint8_t> d_ds(sizeof(h_ds));
    CK(cudaMemcpy(d_ds.p, &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice));
    auto* const ds = reinterpret_cast<ring::GpuRingDevState*>(d_ds.p);
    for (size_t ri = 0; ri < rows_list.size(); ++ri) {
        const int M = rows_list[ri], U = u_list[std::min(ri, u_list.size() - 1)];
        const size_t np = static_cast<size_t>(M) * kTopK;
        std::vector<Csr> layers;
        std::memset(h_tables, 0, 2 * kLayers * kE * sizeof(uint8_t*));
        size_t experts = 0;
        int next_slot = 0;
        for (int l = 0; l < kLayers; ++l) {
            layers.push_back(make_csr(M, U, shared, rng));
            const Csr& c = layers.back();
            experts += c.active.size();
            for (size_t i = 0; i < c.active.size(); ++i) {
                if (static_cast<int>(i) < cold && (l * miss) % kLayers < miss) {
                    if (!drive) h_tables[(kLayers + l) * kE + c.active[i]] = tp2::make_slot_ref(h_stage + ((l * cold + i) % kStage) * kBlob, true);
                } else {
                    h_tables[l * kE + c.active[i]] = tp2::make_slot_ref(pool_base + (next_slot++ % pool) * kSlot.stride_bytes, true);
                }
            }
        }
        std::copy(h_tables, h_tables + tables0.size(), tables0.begin());
        const PassCsr& whole = buf.make<PassCsr>(layers, 0, M);
        const PassCsr* cur = &whole; // the pass that the launches below read

        auto &d_x = buf.own<uint8_t>(static_cast<size_t>(M) * kH), &d_xs = buf.own<uint8_t>(static_cast<size_t>(M) * kKbH);
        {
            std::vector<uint8_t> x(d_x.n), xs(d_xs.n);
            for (auto& v : x) v = static_cast<uint8_t>(rng() & 0xBFu);
            for (auto& v : xs) v = static_cast<uint8_t>(122u + rng() % 6u);
            d_x.up(x); d_xs.up(xs);
        }
        // The scratch memory of the engine, for all row counts.
        auto &d_act = buf.same<uint8_t>("act", max_np * kI), &d_sc = buf.same<uint8_t>("sc", max_np * (kI / 32));
        auto& d_strip_ctrs = buf.same<uint32_t>("strips", ds41::split_strips::kCounterWords);
        const size_t n_out = static_cast<size_t>(kLayers) * M * kH;
        auto &d_part = buf.same<float>("part", max_np * kH), &d_shared = buf.same<float>("shared", max_m * kH),
             &d_out = buf.same<float>("out", kLayers * max_m * kH);
        auto &d_hot_ei = buf.same<int32_t>("hot_ei", kE), &d_cold_ei = buf.same<int32_t>("cold_ei", kE), &d_cold_eids = buf.same<int32_t>("cold_eids", kE),
             &d_nhot = buf.same<int32_t>("nhot", 1), &d_ncold = buf.same<int32_t>("ncold", 1), &d_nmiss = buf.same<int32_t>("nmiss", 1);
        auto &d_wait = buf.same<uint32_t>("wait", 1), &d_ctrs = buf.same<uint32_t>("ctrs", 16),
             &d_promo = buf.same<uint32_t>("promo", sp::kTp2PromoCtrWords), &d_sink = buf.same<uint32_t>("sink", 1);
        auto& d_orders = buf.same<sp::PromoOrders>("orders", 1);
        auto &d_seq = buf.same<uint64_t>("seq", 1), &d_step = buf.same<uint64_t>("step", 1);
        d_seq.up({db->req_seq}); // the proxy goes on counting from the row count before
        {
            std::vector<float> s(d_shared.n);
            for (size_t i = 0; i < s.size(); ++i) s[i] = 0.001f * static_cast<float>(i % 977);
            d_shared.up(s);
        }

        // The shared expert: ten of them, so that none is still in the L2.
        constexpr size_t kShW = static_cast<size_t>(kI) * kH, kShS = kShW / 1024, kShN = 10;
        auto &d_shw = buf.same<uint8_t>("shw", beside ? 3 * kShN * kShW : 1), &d_shs = buf.same<uint8_t>("shs", beside ? 3 * kShN * kShS : 1);
        auto &d_sh_act = buf.same<uint8_t>("sh_act", max_m * kI), &d_sh_sc = buf.same<uint8_t>("sh_sc", max_m * (kI / 32));
        auto& d_sh_gu  = buf.same<float>("sh_gu", 2 * max_m * kI);
        auto& d_sh_ctr = buf.same<uint32_t>("sh_ctr", 16 * (kI / 32));
        if (beside && ri == 0) {
            std::vector<uint8_t> w(d_shw.n), sc(d_shs.n);
            for (size_t i = 0; i < w.size(); i += 4) { const uint32_t v = rng() & 0xBFBFBFBFu; std::memcpy(&w[i], &v, 4); }
            for (auto& v : sc) v = static_cast<uint8_t>(119u + rng() % 6u);
            d_shw.up(w); d_shs.up(sc);
        }
        auto shared_expert = [&](int l, cudaStream_t st) {
            const uint8_t* w = d_shw.p + (l % kShN) * 3 * kShW;
            const uint8_t* c = d_shs.p + (l % kShN) * 3 * kShS;
            CK(ds41::decode_fused::launch_shared_w1w3_swiglu_quant_p12(d_x.p, d_xs.p, w, c, w + kShW, c + kShS, d_sh_gu.p, d_sh_ctr.p,
                                                                       d_sh_act.p, d_sh_sc.p, M, kI, kH, st));
            CK(ds41::decode_fused::launch_shared_w2_p12(d_sh_act.p, d_sh_sc.p, w + 2 * kShW, c + 2 * kShS, d_shared.p, M, kH, kI, 0, kI, st));
        };

        const size_t route = beside == 2 ? 1 : 0;
        cudaEvent_t  ev[7];
        for (auto& e : ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        auto &d_rx = buf.same<uint16_t>("rx", route * max_m * kH + 1), &d_gate = buf.same<uint16_t>("gate", route * 4 * kE * kH + 1);
        auto &d_raw = buf.same<float>("raw", max_m * kE), &d_bias = buf.same<float>("bias", kE), &d_r_w = buf.same<float>("r_w", max_np),
             &d_r_pw = buf.same<float>("r_pw", max_np);
        auto &d_r_ids = buf.same<int32_t>("r_ids", max_np), &d_r_act = buf.same<int32_t>("r_act", kE), &d_r_offs = buf.same<int32_t>("r_offs", kE + 1),
             &d_r_rows = buf.same<int32_t>("r_rows", max_np), &d_r_pairs = buf.same<int32_t>("r_pairs", max_np), &d_r_n = buf.same<int32_t>("r_n", 1);
        auto& d_r_slot = buf.same<uint8_t>("r_slot", max_np);
        auto& d_r_ctr  = buf.same<uint32_t>("r_ctr", 64);
        if (route && ri == 0) {
            for (auto* d : {&d_rx, &d_gate}) {
                std::vector<uint16_t> v(d->n);
                for (auto& x : v) x = static_cast<uint16_t>(0x3C00u | (rng() & 0x80FFu)); // about 0.01, both signs
                d->up(v);
            }
        }
        // What the engine launches between the attention and the split, as far as it reaches into the split.
        auto router_and_shared = [&](int l, cudaStream_t s, cudaStream_t side_w2) {
            const uint8_t* w = d_shw.p + (l % kShN) * 3 * kShW;
            const uint8_t* c = d_shs.p + (l % kShN) * 3 * kShS;
            CK(ds41::decode_fused::launch_binv_cosched_shared_w1w3_plus_router_gemv_p17e(
                d_x.p, d_xs.p, w, c, w + kShW, c + kShS, d_sh_gu.p, d_sh_ctr.p, d_sh_act.p, d_sh_sc.p, kI,
                reinterpret_cast<const __nv_bfloat16*>(d_rx.p), reinterpret_cast<const __nv_bfloat16*>(d_gate.p + (l % 4) * static_cast<size_t>(kE) * kH),
                d_raw.p, M, kH, s));
            CK(cudaEventRecord(ev[4], s)); CK(cudaStreamWaitEvent(side_w2, ev[4], 0));
            CK(ds41::decode_fused::launch_shared_w2_p12(d_sh_act.p, d_sh_sc.p, w + 2 * kShW, c + 2 * kShS, d_shared.p, M, kH, kI, 0, kI, side_w2));
            CK(cudaEventRecord(ev[5], side_w2));
            CK(ds41::decode_fused::launch_router_topk6_csr_p15i(
                d_raw.p, d_bias.p, ds41::pack::DTYPE_F32, d_r_ids.p, d_r_w.p, d_r_act.p, d_r_offs.p, d_r_rows.p, d_r_pw.p, d_r_pairs.p,
                d_r_slot.p, d_r_n.p, d_r_ctr.p, M, s));
        };

        auto router_alone = [&](int l, cudaStream_t s) { // DS41_OFFLOAD_DOORBELL_FIRST: shared_expert() follows behind the split
            CK(ds41::decode_fused::launch_binv_router_only_gemv_p17e(
                reinterpret_cast<const __nv_bfloat16*>(d_rx.p), reinterpret_cast<const __nv_bfloat16*>(d_gate.p + (l % 4) * static_cast<size_t>(kE) * kH),
                d_raw.p, M, kI, kH, s));
            CK(ds41::decode_fused::launch_router_topk6_csr_p15i(
                d_raw.p, d_bias.p, ds41::pack::DTYPE_F32, d_r_ids.p, d_r_w.p, d_r_act.p, d_r_offs.p, d_r_rows.p, d_r_pw.p, d_r_pairs.p,
                d_r_slot.p, d_r_n.p, d_r_ctr.p, M, s));
        };

        struct Arm { std::string name; std::function<void(int, cudaStream_t)> layer; bool compare; };
        std::vector<Arm> arms;
        auto csr_of = [&](int l, cudaStream_t st) {
            CK(sp::launch_tp2_split_hot_cold_csr(
                cur->active.p + l * kE, cur->offs.p + l * (kE + 1), cur->rows.p + l * cur->np, cur->slot.p + l * cur->np, cur->nact.p + l,
                h_tables + l * kE, h_tables + (kLayers + l) * kE, d_hot_ei.p, d_cold_ei.p, d_cold_eids.p,
                d_nhot.p, d_ncold.p, d_nmiss.p, d_wait.p, nullptr, d_ctrs.p, db, d_seq.p, cur->m, static_cast<uint32_t>(l),
                tp2::kTp2PhaseDecodeSplit, 0u, 1ull, true, st, h_fault, sp::decode_doorbell_flags(true, true, early ? 1 : 2, nullptr), 200000000u,
                d_hot_act.p, d_step.p, nullptr, 0.0f, d_strip_ctrs.p));
        };
        auto combine = [&](int l, cudaStream_t st) {
            const size_t at = cur->m0;
            CK(sp::launch_tp2_canonical_combine_f32(d_shared.p + at * kH, d_part.p, d_out.p + (static_cast<size_t>(l) * M + at) * kH, cur->m, kH, st, true, h_fault, 0, 0, nullptr, d_snap.p));
        };
        auto combine_tx = [&](int l, cudaStream_t s) { // DS41_TP2_COMBINE_TX, and one copy so that the sum can be compared
            CK(sp::launch_tp2_canonical_combine_f32(d_shared.p, d_part.p, nullptr, M, kH, s, true, h_fault, 0, 0, nullptr, d_snap.p,
                                                    sp::Tp2CombineTx{ctrl, ds}));
            const size_t n = static_cast<size_t>(M) * kH;
            fetch_tx_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(ds, d_out.p + l * n, n);
            CK(cudaPeekAtLastError());
        };
        auto w13 = [&](int l, cudaStream_t st) {
            sp::rt_tp2_split_w1w3_kernel<true, false, true><<<sms * 4, 128, 0, st>>>(
                d_x.p + cur->m0 * kH, d_xs.p + cur->m0 * kKbH, cur->rows.p + l * cur->np, cur->rw.p + l * cur->np, cur->offs.p + l * (kE + 1), cur->active.p + l * kE, d_hot_ei.p, d_nhot.p,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_hot_act.p, d_act.p, d_sc.p, kH, kI, d_ctrs.p, h_fault,
                sp::make_offload_blob_offsets(kI, kH));
            CK(cudaPeekAtLastError());
        };
        auto phase_a = [&](int l, cudaStream_t st, bool stream) {
            CK(sp::launch_tp2_decode_phase_a_hot_slots(
                d_x.p + cur->m0 * kH, d_xs.p + cur->m0 * kKbH, cur->rows.p + l * cur->np, cur->rw.p + l * cur->np, cur->slot.p + l * cur->np, cur->offs.p + l * (kE + 1), cur->active.p + l * kE,
                d_hot_ei.p, d_nhot.p, d_hot_act.p, d_act.p, d_sc.p, d_part.p, d_ctrs.p, cur->m, kH, kI, sms, st, true, false, h_fault, stream, d_strip_ctrs.p));
        };
        auto phase_b = [&](int l, cudaStream_t st, bool stream) {
            CK(sp::launch_tp2_decode_phase_b_cold_pipelined(
                d_x.p + cur->m0 * kH, d_xs.p + cur->m0 * kKbH, cur->rows.p + l * cur->np, cur->rw.p + l * cur->np, cur->slot.p + l * cur->np, cur->offs.p + l * (kE + 1), cur->active.p + l * kE,
                d_cold_ei.p, d_ncold.p, h_tables + (kLayers + l) * kE, d_act.p, d_sc.p, d_part.p, d_ctrs.p, db, d_seq.p, d_wait.p,
                h_fault, cur->m, kH, kI, sms, st, 200000000u, nullptr, d_cold_eids.p, d_cold_act.p,
                sp::Tp2EarlyPromote{d_promo.p, static_cast<uint32_t>(l), kBlob, early ? 16 : 0, d_orders.p}, stream));
        };
        auto promote = [&](int l, cudaStream_t st) {
            CK(sp::launch_tp2_promote_staging_to_resident(
                db, d_seq.p, d_wait.p, h_fault, h_tables + l * kE, h_tables + (kLayers + l) * kE, d_promo.p, static_cast<uint32_t>(l), st, kBlob, 16,
                nullptr, nullptr, d_cold_eids.p, d_ncold.p, d_act.p, cur->np * kI, d_sc.p, cur->np * (kI / 32), early, d_orders.p));
        };
        auto rd = [&](int l, cudaStream_t st, size_t off, size_t bytes) {
            read_floor_kernel<<<sms * 4, 128, 0, st>>>(d_hot_act.p, cur->active.p + l * kE, cur->nact.p + l, off, bytes, d_ctrs.p, d_sink.p);
            CK(cudaPeekAtLastError());
        };
        auto stage = [&](int l, cudaStream_t st, bool stream) {
            csr_of(l, st); phase_a(l, st, stream); phase_b(l, st, stream); combine(l, st);
            if (!cold || drive) promote(l, st);
        };
        const size_t w1b = kSlot.raw.w1_bytes;
        for (int lv : {0, 1}) {
            const std::string n = " stream " + std::to_string(lv);
            arms.push_back({"stage" + n, [&, lv](int l, cudaStream_t st) { if (beside) shared_expert(l, st); stage(l, st, lv); }, true});
        }
        std::list<PassCsr> cuts;
        for (int most : pieces) {
            if (most < 1 || most >= M) continue;
            std::vector<const PassCsr*> of;
            for (int m0 = 0; m0 < M; m0 += most) of.push_back(&cuts.emplace_back(layers, m0, std::min(most, M - m0)));
            arms.push_back({"pieces " + std::to_string(most), [&, of](int l, cudaStream_t st) {
                if (beside) shared_expert(l, st);
                for (const PassCsr* p : of) { cur = p; stage(l, st, true); }
                cur = &whole;
            }, true});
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
        // As in the engine: the promotion beside the combine.
        cudaStream_t st, aux, side;
        CK(cudaStreamCreate(&st)); CK(cudaStreamCreate(&aux)); CK(cudaStreamCreate(&side));
        auto fork = [&](cudaStream_t from, cudaStream_t to, int e) { CK(cudaEventRecord(ev[e], from)); CK(cudaStreamWaitEvent(to, ev[e], 0)); };
        auto tail = [&](int l, cudaStream_t s) { fork(s, aux, 0); promote(l, aux); CK(cudaEventRecord(ev[1], aux)); combine(l, s); CK(cudaStreamWaitEvent(s, ev[1], 0)); };
        auto begin = [&](int l, cudaStream_t s) {
            if (route) router_and_shared(l, s, aux);
            else if (beside) { fork(s, aux, 4); shared_expert(l, aux); CK(cudaEventRecord(ev[5], aux)); }
            csr_of(l, s);
        };
        auto end = [&](int l, cudaStream_t s) { if (beside) CK(cudaStreamWaitEvent(s, ev[5], 0)); tail(l, s); };
        for (const char* n : {"X0 one stream", "X9 one stream again"}) {
            arms.push_back({n, [&](int l, cudaStream_t s) { begin(l, s); phase_a(l, s, true); phase_b(l, s, true); end(l, s); }, true});
        }
        arms.push_back({"X1 two streams", [&](int l, cudaStream_t s) { begin(l, s); fork(s, side, 2); phase_a(l, s, true); phase_b(l, side, true); fork(side, s, 3); end(l, s); }, true});
        arms.push_back({"X2 two, cold first", [&](int l, cudaStream_t s) { begin(l, s); fork(s, side, 2); phase_b(l, side, true); phase_a(l, s, true); fork(side, s, 3); end(l, s); }, true});
        if (route) {
            // `two`: the cold experts on `side`. `late`: the promotions too, up to the split of the next layer (DS41_TP2_PROMO_STREAM).
            const auto doorbell_first = [&](bool two, bool late, bool tx = false) {
                return [&, two, late, tx](int l, cudaStream_t s) {
                    const bool first = M <= ds41::tp3_rank2::kRouterMaxRows; // with more rows the engine keeps the grid of both
                    if (first) router_alone(l, s);
                    else       router_and_shared(l, s, aux);
                    if (late && l > 0) fork(side, s, 6);
                    csr_of(l, s);
                    if (first) { fork(s, aux, 4); shared_expert(l, aux); CK(cudaEventRecord(ev[5], aux)); }
                    if (two) fork(s, side, 2);
                    phase_a(l, s, true);
                    phase_b(l, two ? side : s, true);
                    if (two) fork(side, s, 3);
                    CK(cudaStreamWaitEvent(s, ev[5], 0));
                    if (!late) { tail(l, s); return; }
                    fork(s, side, 0); promote(l, side);
                    if (tx) combine_tx(l, s); else combine(l, s);
                    if (l == kLayers - 1) fork(side, s, 6);
                };
            };
            arms.push_back({"X4 doorbell first", doorbell_first(false, false), true});
            arms.push_back({"X5 and two streams", doorbell_first(true, false), true});
            arms.push_back({"X6 and late promo", doorbell_first(true, true), true});
            arms.push_back({"X7 and direct send", doorbell_first(true, true, true), true});
        }
        if (!cold) arms.push_back({"X3 no cold launches", [&](int l, cudaStream_t s) { begin(l, s); phase_a(l, s, true); end(l, s); }, true});
        cudaEvent_t late;
        CK(cudaEventCreateWithFlags(&late, cudaEventDisableTiming));
        arms.push_back({"X4 all three", [&](int l, cudaStream_t s) {
            const auto join = [&] { CK(cudaEventRecord(late, side)); CK(cudaStreamWaitEvent(s, late, 0)); };
            if (l > 0) join(); // the promotions of the layer before
            begin(l, s); fork(s, side, 2); phase_a(l, s, true); phase_b(l, side, true); fork(side, s, 3);
            if (beside) CK(cudaStreamWaitEvent(s, ev[5], 0));
            fork(s, side, 0); promote(l, side);
            combine_tx(l, s);
            if (l + 1 == kLayers) join();
        }, true});
        if (drive) arms.erase(arms.begin() + 2, std::find_if(arms.begin(), arms.end(), [](const Arm& a) { return a.name[0] == 'X'; })); // not made for a drive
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
            for (size_t k = 0; k < arms.size(); ++k) {
                const size_t a = r == 0 ? k : (k + static_cast<size_t>(r)) % arms.size(); // no arm always follows the same one
                if (!only.empty() && arms[a].name.find(only) == std::string::npos && (a != 0 || r > 0)) continue;
                if (arms[a].compare) CK(cudaMemset(d_out.p, 0xFF, d_out.n * sizeof(float)));
                CK(cudaMemset(d_part.p, 0xFF, d_part.n * sizeof(float))); // nobody may use the partials of the arm before
                CK(cudaMemset(d_act.p, 0x7F, d_act.n));
                if (beside) CK(cudaMemset(d_shared.p, 0xFF, d_shared.n * sizeof(float)));
                CK(cudaDeviceSynchronize());
                std::copy(tables0.begin(), tables0.end(), h_tables);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                const auto t0 = std::chrono::steady_clock::now();
                if (eager) for (int l = 0; l < kLayers; ++l) arms[a].layer(l, st);
                else       CK(cudaGraphLaunch(exec[a], st));
                CK(cudaStreamSynchronize(st));
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (r >= 2) t[a].push_back(us);
                if (arms[a].compare) {
                    const std::vector<float> out = d_out.down(n_out);
                    if (ref.empty()) {
                        ref = out;
                        size_t live = 0;
                        for (float v : ref) live += v == v && v != 0.0f;
                        if (live < ref.size() * 9 / 10) { std::printf("REFERENCE IS EMPTY: %zu of %zu\n", live, ref.size()); bad = 1; }
                    } else if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                        std::printf("BYTES DIFFER: %s at M=%d, repetition %d\n", arms[a].name.c_str(), M, r);
                        bad = 1;
                    }
                }
            }
        }
        check_promoted();
        const double mb = static_cast<double>(experts) * 3.0 * kSlot.raw.w1_bytes * 1e-6;
        std::printf("width=%d rows=%d experts/layer=%.1f cold=%d in %d layers, %d served, %s, weights=%.0f MB, at 235 GB/s %.0f us\n", kI, M,
                    static_cast<double>(experts) / kLayers, cold, cold ? miss : 0, served.load(), eager ? "eager" : route ? "graph, router and shared expert" : beside ? "graph, shared expert" : "graph", mb, mb / 235e3 * 1e6);
        size_t x0 = 0;
        while (x0 < arms.size() && arms[x0].name[0] != 'X') ++x0;
        const std::vector<double> by_rep = x0 < arms.size() ? t[x0] : std::vector<double>();
        for (size_t a = 0; a < arms.size(); ++a) {
            if (t[a].empty()) continue;
            if (x0 < arms.size() && a != x0 && arms[a].name[0] == 'X' && t[a].size() == t[x0].size()) { // same repetition
                std::vector<double> d;
                for (size_t i = 0; i < t[a].size(); ++i) d.push_back(t[a][i] - by_rep[i]);
                std::sort(d.begin(), d.end());
                const size_t q = d.size() / 10; // without the outer tenths
                double sum = 0, sq = 0;
                for (size_t i = q; i < d.size() - q; ++i) { sum += d[i]; sq += d[i] * d[i]; }
                const double n = static_cast<double>(d.size() - 2 * q), mean = sum / n;
                std::printf("  %-20s against X0 %+7.0f us, standard error %.0f\n", arms[a].name.c_str(), mean,
                            std::sqrt(std::max(0.0, sq / n - mean * mean) / n));
            }
            std::sort(t[a].begin(), t[a].end());
            std::printf("  %-20s min %8.0f  median %8.0f us\n", arms[a].name.c_str(), t[a][0], t[a][t[a].size() / 2]);
        }
        std::fflush(stdout);
        const auto keep_ref = std::make_shared<const std::vector<float>>(ref);
        for (size_t a = 0; a < exec.size(); ++a) {
            if (mix > 0 && arms[a].name[0] == 'X') steps.push_back({M, arms[a].name, exec[a], keep_ref, tables0});
            else CK(cudaGraphExecDestroy(exec[a]));
        }
        for (cudaStream_t x : {st, aux, side}) CK(cudaStreamDestroy(x));
        for (cudaEvent_t e : ev) CK(cudaEventDestroy(e));
        CK(cudaEventDestroy(late));
    }
    if (!steps.empty()) {
        cudaStream_t st;
        CK(cudaStreamCreate(&st));
        auto& d_out = buf.same<float>("out", 0);
        int last = -1, over = 0, wrong = 0;
        for (int i = 0; i < mix; ++i) {
            size_t k = rng() % steps.size();
            for (int t = 0; t < 100 && steps[k].M == last; ++t) k = rng() % steps.size();
            const Step& s = steps[k];
            over += last >= 0 && (last > 32) != (s.M > 32);
            last = s.M;
            CK(cudaMemset(d_out.p, 0xFF, d_out.n * sizeof(float)));
            CK(cudaDeviceSynchronize());
            std::copy(s.tables.begin(), s.tables.end(), h_tables);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            CK(cudaGraphLaunch(s.exec, st));
            CK(cudaStreamSynchronize(st));
            const std::vector<float> out = d_out.down(s.ref->size());
            if (std::memcmp(out.data(), s.ref->data(), out.size() * sizeof(float)) != 0) {
                if (++wrong <= 8) std::printf("BYTES DIFFER: mixed step %d, %s at M=%d\n", i, s.name.c_str(), s.M);
                bad = 1;
            }
        }
        check_promoted();
        std::printf("%d mixed steps of %zu graphs, %d changes across 32 rows, %d served, %d wrong\n", mix, steps.size(), over, served.load(), wrong);
        for (const Step& s : steps) CK(cudaGraphExecDestroy(s.exec));
        CK(cudaStreamDestroy(st));
    }
    if (ctrl->fault != 0) { std::printf("RING FAULT\n"); bad = 1; }
    CK(cudaFreeHost(ctrl)); CK(cudaFreeHost(tx_buf));
    stop = true;
    proxy.join();
    std::printf(bad ? "FAIL\n" : "PASS: all variants give the same bytes\n");
    return bad;
}

int main(int argc, char** argv) {
    int width = 1152;
    for (int i = 1; i + 1 < argc; ++i) if (!std::strcmp(argv[i], "--width")) width = std::atoi(argv[i + 1]);
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    return width == 2304 ? run<2304>(argc, argv) : run<1152>(argc, argv);
}
