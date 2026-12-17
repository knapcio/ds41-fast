// make test-p41f-gpu on GB10. Synthetic single-layer graph replays.
#include "ds41_csa2_longctx.cuh"
#include "ds41_decode_moe_lpt.cuh"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace ds41;
namespace lpt = ds41::decode_moe_lpt;
constexpr int H = kHiddenSize, I = kMoeInterPerRank, E = kNumRoutedExperts, M = 6;
std::mt19937 rng(41);

#define CUDA(call) do { cudaError_t ec = (call); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(ec)); \
    std::exit(1); } } while (0)

struct Arena {
    std::vector<void*> ptrs;
    template<class T> T* alloc(size_t n) {
        void* p;
        CUDA(cudaMalloc(&p, sizeof(T) * n));
        ptrs.push_back(p);
        CUDA(cudaMemset(p, 0, sizeof(T) * n));
        return static_cast<T*>(p);
    }
    template<class T> T* upload(const std::vector<T>& src) {
        T* p = alloc<T>(src.size());
        CUDA(cudaMemcpy(p, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    uint8_t* bytes(size_t n, unsigned lo, unsigned span) {
        std::vector<uint8_t> data(n);
        for (auto& x : data) x = lo + rng() % span;
        return upload(data);
    }
    __nv_bfloat16* bf(size_t n) {
        std::vector<__nv_bfloat16> data(n);
        for (auto& x : data) x = __float2bfloat16_rn((int(rng() % 129) - 64) / 256.f);
        return upload(data);
    }
    ~Arena() { for (auto p : ptrs) CUDA(cudaFree(p)); }
};

template<class T> std::vector<T> read(T* p, size_t n) {
    std::vector<T> v(n);
    CUDA(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

template<class T> void compare(const std::vector<T>& ref, T* p, const char* what) {
    auto got = read(p, ref.size());
    for (size_t i = 0; i < ref.size(); ++i)
        if (std::memcmp(&got[i], &ref[i], sizeof(T))) {
            std::fprintf(stderr, "%s mismatch at %zu\n", what, i);
            std::exit(1);
        }
}

// Flush between samples outside the timed interval. Compare after repeated
// replays to catch stale scratch or counters surviving the previous launch.
template<class Launch> float bench(cudaStream_t s, Launch launch) {
    Arena a;
    constexpr size_t bytes = 48u << 20;
    auto* flush = a.alloc<uint8_t>(bytes);
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cudaEvent_t start{}, end{};
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&end));
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    launch();
    CUDA(cudaGetLastError());
    CUDA(cudaStreamEndCapture(s, &graph));
    CUDA(cudaGraphInstantiate(&exec, graph, 0));
    std::vector<float> times;
    for (int i = 0; i < 13; ++i) {
        CUDA(cudaMemsetAsync(flush, i, bytes, s));
        CUDA(cudaEventRecord(start, s));
        CUDA(cudaGraphLaunch(exec, s));
        CUDA(cudaEventRecord(end, s));
        CUDA(cudaEventSynchronize(end));
        float ms = 0;
        CUDA(cudaEventElapsedTime(&ms, start, end));
        if (i >= 2) times.push_back(ms * 1000.f);
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(end));
    CUDA(cudaGraphExecDestroy(exec));
    CUDA(cudaGraphDestroy(graph));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void attention(cudaStream_t s) {
    Arena a;
    constexpr int heads = kHeadsPerRank, size = M * heads * kHeadDim;
    auto* q = a.bf(size);
    auto* ring = a.bf(kSwaWindow * kHeadDim);
    auto* cur = a.bf(M * kHeadDim);
    auto* kv = a.bytes(kIndexTopK * kKvEntryBytes, 16, 40);
    auto* slot = a.alloc<int>(M);
    auto* sink = a.alloc<float>(heads);
    auto* freq = a.upload(std::vector<float>(32, 0.003f));
    auto* out = a.alloc<uint8_t>(size);
    auto* sc = a.alloc<uint8_t>(size / 32);
    auto* so = a.alloc<float>(size * 3);
    auto* ml = a.alloc<float>(M * heads * 6);
    auto* table = a.upload(std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7});
    for (int n : {31, 128, 257, 511, 512}) for (int ratio : {1, 2}) {
        std::vector<int> positions(M), counts(M), keys(M * kIndexTopK);
        for (int r = 0; r < M; ++r) {
            positions[r] = n - M + r;
            counts[r] = (positions[r] + 1) / ratio;
            for (int j = 0; j < counts[r]; ++j) keys[r * kIndexTopK + j] = j;
        }
        auto* pos = a.upload(positions);
        auto* count = a.upload(counts);
        auto* top = a.upload(keys);
        auto run = [&](int hp, int m) {
            return bench(s, [&] {
                longctx::launch_flash_decode_cqsp_splitk<false>(
                    q, cur, ring, nullptr, kv, nullptr, table, top, count, ratio == 1 ? top : nullptr,
                    slot, pos, sink, pack::DTYPE_F32, freq, nullptr, out, sc, so, ml, 0.04419417f,
                    m, heads, 0, 0, 1, 0, ratio, 8, 64, 3, s, n - M, nullptr, hp);
            });
        };
        const float base = run(8, M);
        auto state = read(so, size * 3), stats = read(ml, M * heads * 6);
        auto values = read(out, size), factors = read(sc, size / 32);
        CUDA(cudaMemset(so, 0xff, size * 3 * sizeof(float)));
        CUDA(cudaMemset(ml, 0xff, M * heads * 6 * sizeof(float)));
        CUDA(cudaMemset(out, 0xff, size));
        CUDA(cudaMemset(sc, 0xff, size / 32));
        const float opt = run(0, M);
        compare(state, so, "attention split O");
        compare(stats, ml, "attention split ML");
        compare(values, out, "attention FP8");
        compare(factors, sc, "attention scales");
        run(0, 1);
        values.resize(size / M);
        factors.resize(size / (32 * M));
        compare(values, out, "attention M1");
        compare(factors, sc, "attention M1 scales");
        std::printf("attention n=%d ratio=%d M6 us 8-head %.3f auto %.3f\n", n, ratio, base, opt);
    }
}

struct Route {
    float raw[M * E], weights[M * kTopK], rw[M * kTopK];
    int ids[M * kTopK], active[E], offsets[E + 1], rows[M * kTopK], map[M * kTopK], count;
    uint32_t ctr[32];
    uint8_t slots[M * kTopK];
};

void router(cudaStream_t s) {
    Arena a;
    auto* act = a.bytes(M * H, 16, 56);
    auto* sa = a.bytes(M * H / 32, 119, 5);
    auto* w1 = a.bytes(H * I, 8, 72);
    auto* w3 = a.bytes(H * I, 8, 72);
    auto* s1 = a.bytes(H * I / 1024, 119, 5);
    auto* s3 = a.bytes(H * I / 1024, 119, 5);
    auto* x = a.bf(M * H);
    auto* gate = a.bf(E * H);
    auto* bias = a.alloc<float>(E);
    auto* ctr = a.alloc<uint32_t>(I / 32);
    auto* scratch = a.alloc<float>(2 * M * I);
    auto* out = a.alloc<uint8_t>(M * I);
    auto* sc = a.alloc<uint8_t>(M * I / 32);
    auto* r = a.alloc<Route>(1);
    auto run = [&](auto input, int m, int pdl) {
        CUDA(cudaMemset(r, 0, sizeof(Route)));
        CUDA(cudaMemset(scratch, 0xff, 2 * M * I * sizeof(float)));
        CUDA(cudaMemset(out, 0xff, M * I));
        CUDA(cudaMemset(sc, 0xff, M * I / 32));
        const float us = bench(s, [&] {
            CUDA(decode_fused::launch_binv_cosched_shared_w1w3_plus_router_gemv_p17e(
                input, sa, w1, s1, w3, s3, scratch, ctr, out, sc, I, x, gate, r->raw, m, H, s, pdl));
            CUDA(decode_fused::launch_router_topk6_csr_p15i(
                r->raw, bias, pack::DTYPE_F32, r->ids, r->weights, r->active, r->offsets,
                r->rows, r->rw, r->map, r->slots, &r->count, r->ctr, m, s, pdl));
        });
        for (auto n : read(ctr, I / 32)) assert(n == 0);
        return us;
    };
    for (int pdl : {0, 1}) {
        const float ref = run(static_cast<const uint8_t*>(act), M, pdl);
        auto route = read(r, 1);
        auto gu = read(scratch, 2 * M * I);
        auto fp = read(out, M * I), sf = read(sc, M * I / 32);
        const float opt = run(act, M, pdl);
        compare(route, r, "router + CSR");
        compare(gu, scratch, "shared W1W3");
        compare(fp, out, "SwiGLU bytes");
        compare(sf, sc, "SwiGLU scales");
        run(act, 1, pdl);
        auto row = read(r, 1);
        assert(!std::memcmp(row[0].raw, route[0].raw, E * sizeof(float)));
        assert(!std::memcmp(row[0].ids, route[0].ids, kTopK * sizeof(int)));
        assert(!std::memcmp(row[0].weights, route[0].weights, kTopK * sizeof(float)));
        fp.resize(I);
        sf.resize(I / 32);
        compare(fp, out, "shared M1");
        compare(sf, sc, "shared M1 scales");
        std::printf("router + shared W1W3 + CSR M6 PDL=%d us P17E %.3f LDG256 %.3f\n", pdl, ref, opt);
    }
}

void w2(cudaStream_t s) {
    Arena a;
    constexpr int pairs = M * kTopK;
    std::vector<uint8_t> blob;
    std::vector<uint32_t> offsets;
    for (int r = 0; r < H; ++r) {
        offsets.push_back(blob.size());
        const int mode = r % 8 == 0 ? 0 : r % 8 == 1 ? 2 : 1;
        blob.push_back(mode);
        if (mode) blob.push_back(119 + rng() % 3);
        for (int i = 0; i < (mode == 0 ? 18 : mode == 1 ? 3 : 5); ++i)
            blob.push_back(mode == 0 ? 119 + rng() % 6 : rng() & 255);
    }
    auto* data = a.upload(blob);
    auto* off = a.upload(offsets);
    std::vector<const uint8_t*> weights(E), scales(E, data);
    std::vector<const uint32_t*> tables(E, off);
    std::vector<int> active, starts, rows;
    std::vector<uint8_t> slots;
    for (int i = 0; i < kTopK; ++i) {
        const int e = i == kTopK - 1 ? E - 1 : i;
        active.push_back(e);
        starts.push_back(i * M);
        weights[e] = a.bytes(H * I / 2, 0, 256);
        for (int r = 0; r < M; ++r) {
            rows.push_back(r);
            slots.push_back(i);
        }
    }
    starts.push_back(pairs);
    scales[E - 1] = a.bytes(H * 18, 118, 6);
    tables[E - 1] = nullptr;
    auto* w = a.upload(weights);
    auto* sc = a.upload(scales);
    auto* tab = a.upload(tables);
    auto* x = a.bytes(pairs * I, 8, 76);
    auto* sx = a.bytes(pairs * 18, 118, 6);
    auto* ids = a.upload(active);
    auto* p = a.upload(starts);
    auto* n = a.upload(std::vector<int>{kTopK});
    auto* rid = a.upload(rows);
    auto* slot = a.upload(slots);
    auto* shared = a.alloc<float>(M * H);
    auto* scratch = a.alloc<float>(pairs * H);
    auto* out = a.alloc<float>(M * H);
    auto* tickets = a.alloc<uint32_t>(M * H / 64);
    auto* state = a.alloc<uint32_t>(lpt::kLptStateU32Count);
    CUDA(cudaDeviceSynchronize());

    // Lookup never builds descriptors. Prepare them before capture, as runtime init does.
    const auto cold = lpt::detail::w2_rows(sc, tab, H, I);
    if (cold.descriptors || cold.table != tab) {
        std::fprintf(stderr, "cold W2 lookup did not return the offsets table\n");
        std::exit(1);
    }
    if (!lpt::detail::prepare_w2_rows(sc, tab, H, I)) {
        std::fprintf(stderr, "W2 descriptor table preparation failed\n");
        std::exit(1);
    }
    const auto prepared = lpt::detail::w2_rows(sc, tab, H, I);
    if (!prepared.descriptors || !prepared.table || prepared.table == tab) {
        std::fprintf(stderr, "missing prepared W2 descriptor table\n");
        std::exit(1);
    }

    // Expert 0 starts with literal, two-bit and one-bit rows. The last expert is uncompressed.
    const uint32_t* row_tables[E];
    CUDA(cudaMemcpy(row_tables, prepared.table, sizeof(row_tables), cudaMemcpyDeviceToHost));
    if (!row_tables[0] || row_tables[E - 1]) {
        std::fprintf(stderr, "unexpected W2 expert row tables\n");
        std::exit(1);
    }
    uint32_t words[3];
    CUDA(cudaMemcpy(words, row_tables[0], sizeof(words), cudaMemcpyDeviceToHost));
    if (words[0] != (inline_w2::kFallback | offsets[0]) ||
        words[1] != (inline_w2::kFallback | offsets[1]) || !inline_w2::is_inline(words[2])) {
        std::fprintf(stderr, "expected both fallback and inline W2 descriptors\n");
        std::exit(1);
    }

    for (bool ticket : {false, true}) {
        auto run = [&](bool encoded) {
            CUDA(cudaMemset(out, encoded ? 0xff : 0, M * H * sizeof(float)));
            return bench(s, [&] {
                const auto view = encoded ? lpt::detail::w2_rows(sc, tab, H, I) : lpt::W2Rows(tab);
                if (view.descriptors != encoded || view.table != (encoded ? prepared.table : tab)) {
                    std::fprintf(stderr, "unexpected W2 descriptor selection during capture\n");
                    std::exit(1);
                }
                auto launch = [&](auto flag) {
                    lpt::rt_moe_decode_w2_lpt_kernel<I, false, false, decltype(flag)::value, 0>
                        <<<144, 128, 0, s>>>(x, sx, p, ids, n, w, sc, view, rid, slot, shared,
                                              scratch, out, tickets, state, H, lpt::LptDirectMrSink{});
                };
                if (ticket) launch(std::true_type{});
                else launch(std::false_type{});
            });
        };
        const float ref = run(false);
        const auto values = read(out, M * H);
        const float opt = run(true);
        compare(values, out, "inline W2 FP32");
        compare(offsets, off, "prefill offsets");
        compare(blob, data, "hybrid bytes");
        for (auto v : read(tickets, M * H / 64)) assert(!v);
        for (auto v : read(state, lpt::kLptStateU32Count)) assert(!v);
        std::printf("W2 M6 ticket=%d us offsets %.3f inline %.3f\n", int(ticket), ref, opt);
    }
}
} // namespace

int main() {
    setenv("DS41_ROUTER_SHARED_LDG256", "1", 1);
    setenv("DS41_INLINE_W2_SCALES", "1", 1);
    unsetenv("DS41_DECODE_ATTN_HEAD_SPLIT");
    cudaStream_t s;
    CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    attention(s);
    router(s);
    w2(s);
    CUDA(cudaStreamDestroy(s));
    std::puts("[PASS] P41F GPU bit comparisons");
}
