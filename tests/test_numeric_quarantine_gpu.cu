// tests/test_numeric_quarantine_gpu.cu - numerical quarantine on a single GB10.
//
//   1. A row with NaN, +Inf, -Inf or an all-zero hidden state reports the fault score from the
//      certified INT8 head and from the BF16 argmax; every other row keeps its clean bits.
//   2. A NaN logit on one rank's shard wins the in-graph 4-rank argmax and the prompt gather.
//   3. The compressed-KV RMSNorm marks exactly the slot that owns a NaN/Inf row and leaves the
//      normalized rows unchanged.
//   4. rt_row_fault_kernel (block/token verification) flags the same rows.
//   5. Router rows with fewer than six eligible experts, or an infinite score sum: every top-k
//      selector gives distinct in-range expert IDs with weight 0, every CSR packer stays a
//      permutation without out-of-bounds writes, only the bad rows are reported, and valid rows
//      keep their bits.
//   6. Prints hashes. Built with -DQUARANTINE_BASELINE against the tree without the change, they
//      must match.
//   The same for the routers that compute their scores: certified INT8, RIDES, fused GEMV, p17e.
// `bench` and `bench-gemv` only measure the changed kernels; compare with the baseline build.
// `gemv` runs only the routers that compute their scores.
#include "../src/ds41_tp4_runtime.cu"

#include <functional>
#include <string>

namespace ds41::runtime {
namespace {
#define REQUIRE(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
#define CU(e) REQUIRE((e) == cudaSuccess)

constexpr int V = 32320, K = kHiddenSize, kMaxRows = 64;

template <class T> T* dev(size_t n) { T* p = nullptr; CU(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> T* pin(size_t n) { T* p = nullptr; CU(cudaHostAlloc(reinterpret_cast<void**>(&p), n * sizeof(T), cudaHostAllocDefault)); return p; }
template <class T> void put(T* d, const std::vector<T>& h) { CU(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> std::vector<T> get(const T* d, size_t n) { std::vector<T> h(n); CU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ULL) {
    for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ULL;
    return h;
}
uint32_t g_rng = 12345u;
float rnd() { g_rng = g_rng * 1664525u + 1013904223u; return static_cast<float>(static_cast<int32_t>(g_rng)) / 2147483648.0f; }

struct Head {
    __nv_bfloat16 *X = dev<__nv_bfloat16>(size_t(kMaxRows) * K), *W = dev<__nv_bfloat16>(size_t(V) * K);
    int8_t* wi8 = dev<int8_t>(size_t(V) * K);
    float *sc = dev<float>(V), *wn = dev<float>(V), *bd = dev<float>(V), *xn = dev<float>(64);
    double* coarse = dev<double>(size_t(64) * V);
    unsigned long long *lb = dev<unsigned long long>(64), *sv = dev<unsigned long long>(64);
    int32_t *sids = dev<int32_t>(size_t(16) * V), *nsurv = dev<int32_t>(64);
    uint64_t *seeds = dev<uint64_t>(64), *pos = dev<uint64_t>(64);
    float *temps = dev<float>(64), *logits = dev<float>(size_t(kMaxRows) * V);
    double* score = dev<double>(64);
    int32_t* id = dev<int32_t>(64);
    CertInt8HeadView ch{};
    void cert(int M, cudaStream_t s = nullptr) {
        launch_rt_cert_int8_lmhead_pass1(X, ch, xn, seeds, pos, temps, coarse, lb, sv, nsurv, M, V, K, 0, s);
        launch_rt_cert_int8_lmhead_rescore(X, W, ch, xn, sv, seeds, pos, temps, coarse, lb, sids, nsurv,
                                           score, id, M, V, K, 0, s);
    }
    void bf16(int M) {
        launch_linear_dense<false, 0>(X, W, pack::DTYPE_BF16, logits, M, V, K, 1.0f, nullptr, 0);
        rt_lm_head_local_argmax_kernel<<<M, 256>>>(logits, seeds, pos, temps, score, id, M, V, 0);
    }
};

template <class F> double time_us(F&& f, int iters = 200) {
    for (int i = 0; i < 20; ++i) f();
    CU(cudaDeviceSynchronize());
    std::vector<double> t;
    for (int r = 0; r < 15; ++r) {
        const auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) f();
        CU(cudaDeviceSynchronize());
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / iters);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// ---- MoE router ------------------------------------------------------------------------------

constexpr int E = kNumRoutedExperts, kRMax = 128, kGuard = 4096;

// Device array with a guard zone on both sides, refilled before each kernel.
template <class T> struct Guarded {
    size_t n; T* base; T* p;
    explicit Guarded(size_t count) : n(count), base(dev<T>(count + 2 * kGuard)), p(base + kGuard) {}
    void reset() { CU(cudaMemset(base, 0x7a, (n + 2 * kGuard) * sizeof(T))); }
    void check() const {
        const auto h = get(base, n + 2 * kGuard);
        const auto* b = reinterpret_cast<const uint8_t*>(h.data());
        for (size_t i = 0; i < kGuard * sizeof(T); ++i)
            REQUIRE(b[i] == 0x7a && b[(n + kGuard) * sizeof(T) + i] == 0x7a);
    }
};

struct Csr {
    Guarded<int32_t> ids{kRMax * 6}, act{E}, offs{E + 1}, rows{kRMax * 6}, t2p{kRMax * 6}, n_act{1}, blk{48 * E};
    Guarded<float> w{kRMax * 6}, rw{kRMax * 6};
    Guarded<uint8_t> slot{kRMax * 6}, packed{size_t(kRMax) * prefill_p21b::kMoeAgRowBytes};
    uint32_t* ctr = dev<uint32_t>(64);
    void reset() {
        ids.reset(); act.reset(); offs.reset(); rows.reset(); t2p.reset(); n_act.reset(); blk.reset();
        w.reset(); rw.reset(); slot.reset(); packed.reset(); CU(cudaMemset(ctr, 0, 256));
    }
    void guards() const {
        ids.check(); act.check(); offs.check(); rows.check(); t2p.check(); n_act.check(); blk.check();
        w.check(); rw.check(); slot.check(); packed.check();
    }
};

struct RouterOut { std::vector<int32_t> ids; std::vector<float> w; };

// The CSR must be a permutation of the M * k pairs, grouped by ascending expert, rows ascending.
RouterOut verify_csr(Csr& c, int M, int k, int n_exp, bool has_slot) {
    c.guards();
    const size_t n = size_t(M) * k;
    RouterOut o{get(c.ids.p, n), get(c.w.p, n)};
    const auto act = get(c.act.p, n_exp), offs = get(c.offs.p, n_exp + 1), rows = get(c.rows.p, n), t2p = get(c.t2p.p, n);
    const auto rw = get(c.rw.p, n); const auto slot = get(c.slot.p, n);
    const int na = get(c.n_act.p, 1)[0];
    REQUIRE(na > 0 && na <= n_exp && offs[0] == 0 && offs[na] == int(n));
    std::vector<int> owner(n, -1), seen(n, 0);
    for (int a = 0; a < na; ++a) {
        REQUIRE(act[a] >= 0 && act[a] < n_exp && (a == 0 || act[a] > act[a - 1]) && offs[a + 1] > offs[a]);
        for (int d = offs[a]; d < offs[a + 1]; ++d) {
            owner[d] = act[a];
            REQUIRE(d == offs[a] || rows[d] > rows[d - 1]); // one pair per row and expert
        }
    }
    for (size_t i = 0; i < n; ++i) {
        const int d = t2p[i];
        REQUIRE(d >= 0 && d < int(n) && seen[d]++ == 0);
        REQUIRE(owner[d] == o.ids[i] && rows[d] == int(i) / k && std::memcmp(&rw[d], &o.w[i], 4) == 0);
        if (has_slot) REQUIRE(slot[d] == i % k);
    }
    return o;
}

// name, max rows, top-k, experts, launches the selector and its packer
struct Router { const char* name; int max_m, k, n_exp; std::function<void(Csr&, const float*, const float*, int)> run; };

std::vector<Router> routers() {
    using namespace decode_fused;
    constexpr uint32_t F32 = pack::DTYPE_F32;
    auto pack1 = [](Csr& c, int M) {
        rt_moe_pack_csr_kernel<<<1, 384>>>(c.ids.p, c.w.p, M, c.act.p, c.offs.p, c.rows.p, c.rw.p, c.t2p.p, c.slot.p,
                                           c.n_act.p, 0, nullptr, nullptr, nullptr, c.ctr);
    };
    auto pack48 = [](Csr& c, int M) {
        rt_moe_pack_csr_hist_kernel<<<kCsrParallelBlocks, 256>>>(c.ids.p, M * 6, c.blk.p);
        rt_moe_pack_csr_scan_kernel<<<1, E>>>(c.blk.p, c.act.p, c.offs.p, c.n_act.p, 0, nullptr, nullptr, nullptr);
        rt_moe_pack_csr_scatter_kernel<<<kCsrParallelBlocks, 256>>>(c.ids.p, c.w.p, M * 6, c.blk.p, c.rows.p, c.rw.p, c.t2p.p, c.slot.p);
    };
    static auto* cand = dev<ShardedRouterCand>(size_t(4) * kRMax * 6);
    static float* shard = dev<float>(size_t(kRMax) * 96);
    auto sharded = [](Csr&, const float* s, const float* b, int M) {
        for (int r = 0; r < 4; ++r) {
            CU(cudaMemcpy2D(shard, 96 * 4, s + r * 96, E * 4, 96 * 4, M, cudaMemcpyDeviceToDevice));
            rt_router_sharded96_top6_mcta_pdl_p15i_kernel<false><<<M, 32>>>(shard, b, pack::DTYPE_F32, cand + size_t(r) * M * 6, M, r * 96);
        }
    };
#define OUT c.ids.p, c.w.p, c.act.p, c.offs.p, c.rows.p, c.rw.p, c.t2p.p, c.slot.p, c.n_act.p, c.ctr
    return {
        {"topk6_csr_p12", 8, 6, E, [=](Csr& c, const float* s, const float* b, int M) {
            rt_router_topk6_csr_p12_kernel<<<1, 256>>>(s, b, F32, OUT, M); }},
        {"topk6_csr_p15i mask", 16, 6, E, [=](Csr& c, const float* s, const float* b, int M) {
            rt_router_topk6_csr_pdl_p15i_kernel<false, 256><<<1, 256>>>(s, b, F32, OUT, M); }},
        {"topk6_csr_p15i 512 mask", 64, 6, E, [=](Csr& c, const float* s, const float* b, int M) {
            rt_router_topk6_csr_pdl_p15i_kernel<false, 512><<<1, 512>>>(s, b, F32, OUT, M); }},
        {"topk6_csr_p15i count", 16, 6, E, [=](Csr& c, const float* s, const float* b, int M) {
            rt_router_topk6_csr_pdl_p15i_kernel<false, 256, 16, false><<<1, 256>>>(s, b, F32, OUT, M); }},
        {"sharded merge p12", 8, 6, E, [=](Csr& c, const float* s, const float* b, int M) {
            sharded(c, s, b, M); rt_router_merge_top6_csr_p12_kernel<<<1, 256>>>(cand, OUT, M); }},
        {"sharded merge p15i", 16, 6, E, [=](Csr& c, const float* s, const float* b, int M) {
            sharded(c, s, b, M); rt_router_merge_top6_csr_pdl_p15i_kernel<false><<<1, 256>>>(cand, OUT, M); }},
        {"topk6_pack_csr_fused", 128, 6, E, [=](Csr& c, const float* s, const float* b, int M) {
            rt_router_topk6_pack_csr_fused_kernel<<<1, E>>>(s, b, F32, M, c.ids.p, c.w.p, c.act.p, c.offs.p, c.rows.p, c.rw.p,
                c.t2p.p, c.slot.p, c.n_act.p, 0, nullptr, nullptr, nullptr, c.ctr); }},
        {"canonical + pack", 128, 6, E, [=](Csr& c, const float* s, const float* b, int M) {
            rt_router_topk6_canonical_kernel<<<M, 32>>>(s, b, F32, c.ids.p, c.w.p, M); pack1(c, M); }},
        {"canonical + pack48", 128, 6, E, [=](Csr& c, const float* s, const float* b, int M) {
            rt_router_topk6_canonical_kernel<<<M, 32>>>(s, b, F32, c.ids.p, c.w.p, M); pack48(c, M); }},
        {"p39e packed + pack48", 128, 6, E, [=](Csr& c, const float* s, const float* b, int M) {
            rt_prefill_p39e_router_packed_kernel<<<(M + 3) / 4, 128>>>(s, b, F32, c.ids.p, c.w.p, M, c.packed.p); pack48(c, M); }},
        {"dspark top3 generic", 64, 3, 128, [=](Csr& c, const float* s, const float* b, int M) {
            rt_router_topk_generic_canonical_kernel<<<M, 32>>>(s, b, F32, c.ids.p, c.w.p, M, 128, 3);
            rt_moe_pack_csr_generic_kernel<<<1, 256>>>(c.ids.p, c.w.p, M, 128, 3, c.act.p, c.offs.p, c.rows.p, c.rw.p, c.t2p.p, c.n_act.p); }},
        {"dspark top3 csr", 64, 3, 128, [=](Csr& c, const float* s, const float* b, int M) {
            dspark_body_opt::dspark_router_topk3_csr_kernel<<<1, 256>>>(s, b, F32, OUT, M, 128); }},
#ifndef QUARANTINE_BASELINE
        // DS41_ROUTER_SORT4 (the default selection of the decode kernel). Not part of the hash.
        {"sort4 mask", 16, 6, E, [=](Csr& c, const float* s, const float* b, int M) {
            rt_router_topk6_csr_pdl_p15i_kernel<false, 256, 16, true, RouterSelect::Sort4><<<1, 256>>>(s, b, F32, OUT, M); }},
        {"sort4 512 mask", 64, 6, E, [=](Csr& c, const float* s, const float* b, int M) {
            rt_router_topk6_csr_pdl_p15i_kernel<false, 512, 64, true, RouterSelect::Sort4><<<1, 512>>>(s, b, F32, OUT, M); }},
        {"sort4 512 mask M128", 128, 6, E, [=](Csr& c, const float* s, const float* b, int M) {
            rt_router_topk6_csr_pdl_p15i_kernel<false, 512, 128, true, RouterSelect::Sort4><<<1, 512>>>(s, b, F32, OUT, M); }},
#endif
    };
#undef OUT
}

void test_router(bool bench) {
    Csr c;
    auto* d_s = dev<float>(size_t(kRMax) * E); auto* d_b = dev<float>(E);
    std::vector<float> bias(E), score(size_t(kRMax) * E);
    for (auto& v : bias) v = 0.3f * rnd();
    for (auto& v : score) v = 0.5f + 0.5f * rnd();
    for (int e = 0; e < 12; ++e) score[size_t(3) * E + e * 7] = 2.0f; // ties
    put(d_b, bias);
#ifndef QUARANTINE_BASELINE
    auto* sink = pin<router_guard::FaultSink>(1);
    auto* row_slot = pin<int32_t>(kRMax);
    std::memset(static_cast<void*>(sink), 0, sizeof(*sink));
    sink->row_slot = row_slot; sink->rows = kRMax;
    CU(cudaMemcpyToSymbol(router_guard::g_fault_sink, &sink, sizeof(sink)));
#endif
    if (bench) {
        put(d_s, score); c.reset();
        for (const auto& r : routers()) {
            const int M = std::min(r.max_m, r.max_m >= 128 ? 128 : 8);
            std::printf("time router %s M=%d %.3f us\n", r.name, M, time_us([&] { r.run(c, d_s, d_b, M); }, 200));
        }
        return;
    }
    uint64_t hash = fnv(nullptr, 0);
    int checks = 0;
    for (const auto& r : routers()) for (int M : {1, 2, 7, 8, 16, 33, 64, 128}) {
        if (M > r.max_m) continue;
        // The drafter reads rows of 128 scores.
        auto clean = score;
        put(d_s, clean); c.reset(); r.run(c, d_s, d_b, M);
        CU(cudaDeviceSynchronize());
        const auto ref = verify_csr(c, M, r.k, r.n_exp, r.k == 6);
        if (std::strncmp(r.name, "sort4", 5) != 0)
            hash = fnv(ref.ids.data(), ref.ids.size() * 4, fnv(ref.w.data(), ref.w.size() * 4, hash));
#ifndef QUARANTINE_BASELINE
        const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
        for (int f = 0; f < kMaxSlots; ++f) REQUIRE(sink->slot_fault[f] == 0u);
        for (int f = 0; f < router_guard::kMaxRows; ++f) REQUIRE(sink->row_fault[f] == 0u);
        for (int kind = 0; kind < 6; ++kind) {
            std::vector<char> bad(M, 0);
            bad[(M * 5) / 7] = 1;
            if (kind >= 4) for (int m = 0; m < M; m += 2) bad[m] = 1; // several, for M = 1 all rows
            auto s = score;
            for (int m = 0; m < M; ++m) if (bad[m]) for (int e = 0; e < r.n_exp; ++e) {
                float& v = s[size_t(m) * r.n_exp + e];
                switch (kind) {
                    case 0: v = nan; break;                                 // no eligible expert
                    case 1: if (e != 1 && e != 5) v = nan; break;           // two, at low IDs
                    case 2: if (e < r.n_exp - 2) v = nan; break;            // two, at the top IDs
                    case 3: if (e == 9) v = inf; break;                     // enough experts, infinite sum
                    case 4: v = -3e30f; break;                              // all below the threshold
                    default: if (e % 97 != 3) v = (e & 1) ? nan : -2e30f;   // mixed
                }
            }
            for (int mode = 0; mode < 4; ++mode) {
                sink->mode = mode; sink->slot = 11; sink->slots = (1ull << 4) | (1ull << 63);
                for (int m = 0; m < kRMax; ++m) row_slot[m] = (m * 3) % kMaxSlots;
                std::memset(sink->row_fault, 0, sizeof(sink->row_fault));
                std::memset(sink->slot_fault, 0, sizeof(sink->slot_fault));
                put(d_s, s); c.reset(); r.run(c, d_s, d_b, M);
                CU(cudaDeviceSynchronize());
                const auto o = verify_csr(c, M, r.k, r.n_exp, r.k == 6);
                std::vector<uint32_t> want_row(router_guard::kMaxRows, 0u), want_slot(kMaxSlots, 0u);
                for (int m = 0; m < M; ++m) {
                    for (int k = 0; k < r.k; ++k) {
                        const size_t i = size_t(m) * r.k + k;
                        REQUIRE(k == 0 || o.ids[i] > o.ids[i - 1]);
                        if (bad[m]) REQUIRE(o.w[i] == 0.0f);
                        else REQUIRE(o.ids[i] == ref.ids[i] && std::memcmp(&o.w[i], &ref.w[i], 4) == 0);
                    }
                    if (!bad[m] || r.k != 6) continue; // the drafter does not report
                    if (mode == router_guard::FaultSink::kRow) want_row[m] = 1u;
                    if (mode == router_guard::FaultSink::kSlot) want_slot[11] = 1u;
                    if (mode == router_guard::FaultSink::kRowSlot) want_slot[row_slot[m]] = 1u;
                    if (mode == router_guard::FaultSink::kAnySlot) want_slot[4] = want_slot[63] = 1u;
                }
                REQUIRE(std::memcmp(want_row.data(), sink->row_fault, sizeof(sink->row_fault)) == 0);
                REQUIRE(std::memcmp(want_slot.data(), sink->slot_fault, sizeof(sink->slot_fault)) == 0);
                ++checks;
            }
        }
        std::memset(sink->row_fault, 0, sizeof(sink->row_fault));
        std::memset(sink->slot_fault, 0, sizeof(sink->slot_fault));
#endif
    }
    std::printf("clean router hash %016llx\nrouter fault checks passed: %d\n", static_cast<unsigned long long>(hash), checks);
}

// Routers that compute the scores themselves: production decode uses the certified INT8 router,
// the others are its fallbacks. Faults enter through the hidden state or the gate bias.
struct GemvRouter { const char* name; std::vector<int> rows; std::function<void(Csr&, int)> run; };

void test_gemv_routers(bool bench) {
    constexpr int Ish = 576, MX = 32;
    const uint32_t F32 = pack::DTYPE_F32;
    Csr c;
    auto *d_x = dev<__nv_bfloat16>(size_t(MX) * K), *d_w = dev<__nv_bfloat16>(size_t(E) * K);
    auto *d_b = dev<float>(E), *raw = dev<float>(size_t(MX) * E), *rscale = dev<float>(E), *rbound = dev<float>(E);
    auto* wi8 = dev<int8_t>(size_t(E) * K);
    auto *smask = dev<uint32_t>(MX * 12), *arrive = dev<uint32_t>(2), *sh_ctr = dev<uint32_t>(Ish / 32);
    auto *ceids = dev<int32_t>(E), *ccnt = dev<int32_t>(1);
    auto filled = [](size_t n, int v) { auto* q = dev<uint8_t>(n); CU(cudaMemset(q, v, n)); return q; };
    auto *a = filled(size_t(MX) * K, 0x38), *asc = filled(size_t(MX) * (K / 32), 127);
    auto *w1 = filled(size_t(Ish) * K, 0x34), *w3 = filled(size_t(Ish) * K, 0x32);
    auto *wsc = filled(size_t(Ish / 32) * (K / 32), 126), *sh_out = dev<uint8_t>(MX * Ish), *sh_sc = dev<uint8_t>(MX * (Ish / 32));
    auto* scr = dev<float>(size_t(2) * MX * Ish);
    CU(cudaMemset(arrive, 0, 8)); CU(cudaMemset(sh_ctr, 0, Ish / 32 * 4));

    std::vector<__nv_bfloat16> x(size_t(MX) * K), w(size_t(E) * K);
    std::vector<float> bias(E);
    for (auto& v : w) v = __float2bfloat16(0.025f * rnd());
    for (auto& v : x) v = __float2bfloat16(1.5f * rnd());
    for (int e = 351; e < 358; ++e) std::copy_n(w.begin() + size_t(350) * K, K, w.begin() + size_t(e) * K); // ties
    for (int e = 0; e < E; ++e) bias[e] = (e >= 350 && e < 358) ? 0.05f : 0.05f * rnd();
    put(d_w, w); put(d_x, x); put(d_b, bias);
    p20bd::cuda::p20d_build_cert_int8_router_kernel<<<E, 256>>>(d_w, wi8, rscale, rbound, E, K);
    CU(cudaDeviceSynchronize());
    const p20bd::CertInt8RouterView cr{wi8, rscale, rbound, E, K};
    const dim3 g48(48, 1), b8(32, 8);
#define OUT c.ids.p, c.w.p, c.act.p, c.offs.p, c.rows.p, c.rw.p, c.t2p.p, c.slot.p, c.n_act.p, c.ctr
    const std::vector<GemvRouter> all = {
        {"certified standalone", {1, 5, 6, 8, 12, 16, 24, 32}, [=](Csr& c, int M) {
            p20bd::cuda::launch_cert_router_standalone(d_x, d_w, cr, d_b, F32, raw, smask, ceids, ccnt, OUT, arrive, M, K, nullptr); }},
        {"certified co-scheduled", {1, 5, 6, 8, 12, 16}, [=](Csr& c, int M) {
            p20bd::cuda::launch_binv_cosched_shared_w1w3_plus_cert_int8_router(a, asc, w1, wsc, w3, wsc, scr, sh_ctr, sh_out, sh_sc, Ish,
                d_x, cr, d_b, F32, raw, smask, ceids, ccnt, arrive, M, K, nullptr);
            p20bd::cuda::launch_cert_router_rescore_topk6_csr(d_x, d_w, d_b, F32, smask, ceids, ccnt, raw, OUT, arrive, M, K, nullptr); }},
        {"rides", {1, 2, 6, 8, 16}, [=](Csr& c, int M) {
            CU(decode_fused::launch_router_rides_p15s(d_x, d_w, d_b, F32, raw, OUT, M, K, nullptr)); }},
        {"gemv fused <1>", {1}, [=](Csr& c, int M) {
            rt_router_gemv_topk6_csr_fused_kernel<1, true><<<g48, b8>>>(d_x, d_w, d_b, F32, raw, OUT, M, K); }},
        {"gemv fused <6>", {6}, [=](Csr& c, int M) {
            rt_router_gemv_topk6_csr_fused_kernel<6, true><<<g48, b8>>>(d_x, d_w, d_b, F32, raw, OUT, M, K); }},
        {"gemv fused <8>", {2, 5, 7, 8}, [=](Csr& c, int M) {
            rt_router_gemv_topk6_csr_fused_kernel<8, false><<<g48, b8>>>(d_x, d_w, d_b, F32, raw, OUT, M, K); }},
        {"p17e co-scheduled fused", {1, 6, 8, 16, 32}, [=](Csr& c, int M) {
            CU(decode_fused::launch_binv_cosched_shared_w1w3_plus_router_p17e(a, asc, w1, wsc, w3, wsc, scr, sh_ctr, sh_out, sh_sc, Ish,
                d_x, d_w, d_b, F32, raw, OUT, M, K, nullptr, -1, true)); }},
    };
#undef OUT
#ifndef QUARANTINE_BASELINE
    auto* sink = pin<router_guard::FaultSink>(1);
    std::memset(static_cast<void*>(sink), 0, sizeof(*sink));
    CU(cudaMemcpyToSymbol(router_guard::g_fault_sink, &sink, sizeof(sink)));
#endif
    if (bench) {
        c.reset();
        for (const auto& r : all) for (const int M : r.rows)
            std::printf("time %s M=%d %.3f us\n", r.name, M, time_us([&] { r.run(c, M); }, 200));
        return;
    }
    for (const auto& r : all) {
    uint64_t hash = fnv(nullptr, 0);
    int checks = 0;
    for (const int M : r.rows) {
        put(d_x, x); put(d_b, bias); c.reset(); r.run(c, M);
        CU(cudaDeviceSynchronize());
        const auto ref = verify_csr(c, M, 6, E, true);
        hash = fnv(ref.ids.data(), ref.ids.size() * 4, fnv(ref.w.data(), ref.w.size() * 4, hash));
#ifndef QUARANTINE_BASELINE
        for (int f = 0; f < kMaxSlots; ++f) REQUIRE(sink->slot_fault[f] == 0u);
        for (int f = 0; f < router_guard::kMaxRows; ++f) REQUIRE(sink->row_fault[f] == 0u);
        for (int kind = 0; kind < 5; ++kind) {
            std::vector<char> bad(M, kind >= 2); // a bad bias hits every row
            auto x2 = x; auto b2 = bias;
            if (kind < 2) for (int m = 0; m < M; ++m) if (kind == 1 ? m % 2 == 0 : m == (M * 5) / 7) {
                bad[m] = 1; x2[size_t(m) * K + 77 + m] = __float2bfloat16(std::numeric_limits<float>::quiet_NaN());
            }
            for (int e = 0; e < E; ++e) {
                if (kind == 2 && e != 1 && e != 5) b2[e] = std::numeric_limits<float>::quiet_NaN(); // two left, low IDs
                if (kind == 3 && e < E - 5) b2[e] = -3e30f;                                          // five left, top IDs
                if (kind == 4) b2[e] = std::numeric_limits<float>::quiet_NaN();                      // none left
            }
            for (int mode = 0; mode < 2; ++mode) {
                sink->mode = mode; sink->slot = 11;
                std::memset(sink->row_fault, 0, sizeof(sink->row_fault));
                std::memset(sink->slot_fault, 0, sizeof(sink->slot_fault));
                put(d_x, x2); put(d_b, b2); c.reset(); r.run(c, M);
                CU(cudaDeviceSynchronize());
                const auto o = verify_csr(c, M, 6, E, true);
                for (int m = 0; m < M; ++m) {
                    for (int k = 0; k < 6; ++k) {
                        const size_t i = size_t(m) * 6 + k;
                        REQUIRE(k == 0 || o.ids[i] > o.ids[i - 1]);
                        if (bad[m]) REQUIRE(o.w[i] == 0.0f);
                        else REQUIRE(o.ids[i] == ref.ids[i] && std::memcmp(&o.w[i], &ref.w[i], 4) == 0);
                    }
                    REQUIRE(sink->row_fault[m] == (mode == 0 && bad[m] ? 1u : 0u));
                }
                for (int f = 0; f < kMaxSlots; ++f) REQUIRE(sink->slot_fault[f] == (mode == 1 && f == 11 ? 1u : 0u));
                ++checks;
            }
        }
        std::memset(sink->slot_fault, 0, sizeof(sink->slot_fault));
#endif
    }
    std::printf("router %-24s clean hash %016llx, fault checks passed: %d\n", r.name, static_cast<unsigned long long>(hash), checks);
    }
}

int run(bool bench) {
    Head h;
    std::vector<__nv_bfloat16> w(size_t(V) * K), x(size_t(kMaxRows) * K);
    for (auto& v : w) v = __float2bfloat16(0.02f * rnd());
    for (auto& v : x) v = __float2bfloat16(1.5f * rnd());
    put(h.W, w);
    std::vector<uint64_t> seeds(64), pos(64);
    std::vector<float> temps(64);
    const float mix[3] = {0.0f, 0.7f, 1.0f};
    for (int m = 0; m < 64; ++m) { seeds[m] = 77u + 13u * m; pos[m] = 1000u + m; temps[m] = mix[m % 3]; }
    put(h.seeds, seeds); put(h.pos, pos); put(h.temps, temps);
    rt_cert_int8_build_kernel<<<V, 256>>>(h.W, h.wi8, h.sc, h.wn, h.bd, V, K);
    CU(cudaDeviceSynchronize());
    h.ch.w_int8 = h.wi8; h.ch.row_scale = h.sc; h.ch.row_wnorm = h.wn; h.ch.row_bound = h.bd;
    h.ch.vocab_local = V; h.ch.vocab_offset = 0; h.ch.hidden_size = K;

    // Clean parity: certified == BF16, and hashes for the baseline comparison.
    uint64_t hash = fnv(nullptr, 0);
    std::vector<std::vector<double>> clean_s(65);
    std::vector<std::vector<int32_t>> clean_i(65);
    put(h.X, x);
    for (const int M : {1, 2, 6, 8, 9, 16, 20, 32, 48, 64}) {
        h.bf16(M);
        const auto rs = get(h.score, M); const auto ri = get(h.id, M);
        h.cert(M);
        clean_s[M] = get(h.score, M); clean_i[M] = get(h.id, M);
        REQUIRE(std::memcmp(rs.data(), clean_s[M].data(), M * 8) == 0 && ri == clean_i[M]);
        hash = fnv(rs.data(), M * 8, fnv(ri.data(), M * 4, hash));
    }
    std::printf("clean head hash %016llx\n", static_cast<unsigned long long>(hash));

    // RMSNorm of compressed latents: clean hash.
    constexpr int D = kHeadDim, L = 2048;
    std::vector<__nv_bfloat16> lat(size_t(L) * D), nw(D, __float2bfloat16(0.9f));
    for (auto& v : lat) v = __float2bfloat16(3.0f * rnd());
    auto* d_lat = dev<__nv_bfloat16>(lat.size()); auto* d_nw = dev<__nv_bfloat16>(D);
    put(d_lat, lat); put(d_nw, nw);
#ifdef QUARANTINE_BASELINE
    rt_rmsnorm_bf16_inplace_kernel<<<L, 256>>>(d_lat, d_nw, pack::DTYPE_BF16, L, D, kRmsNormEps);
#else
    uint32_t* word = pin<uint32_t>(kMaxSlots);
    std::memset(word, 0, kMaxSlots * 4);
    rt_rmsnorm_bf16_inplace_kernel<<<L, 256>>>(d_lat, d_nw, pack::DTYPE_BF16, L, D, kRmsNormEps, word, nullptr, 5);
#endif
    const auto lat_clean = get(d_lat, lat.size());
    std::printf("clean norm hash %016llx\n", static_cast<unsigned long long>(fnv(lat_clean.data(), lat_clean.size() * 2)));

    if (bench) {
    for (const int M : {1, 6, 8, 20}) std::printf("time cert_head M=%d %.2f us\n", M, time_us([&] { h.cert(M); }, 40));
    auto* d_loc = dev<DistributedArgmaxCandidate>(64);
    h.cert(8);
#ifndef QUARANTINE_BASELINE
    uint32_t* sink_rows = pin<uint32_t>(router_guard::kMaxRows); // host-mapped, as in the runtime
    std::memset(sink_rows, 0, router_guard::kMaxRows * 4);
#endif
    std::printf("time rescore_final+pack M=8 %.3f us\n", time_us([&] {
#ifdef QUARANTINE_BASELINE
        rt_cert_int8_rescore_final_kernel<<<8, 32>>>(h.coarse, reinterpret_cast<int32_t*>(h.coarse + 8 * 48), h.score, h.id, 8, 48, 0);
#else
        rt_cert_int8_rescore_final_kernel<<<8, 32>>>(h.coarse, reinterpret_cast<int32_t*>(h.coarse + 8 * 48), h.score, h.id, 8, 48, 0, h.xn);
#endif
#ifdef QUARANTINE_BASELINE
        rt_lm_head_pack_arg_cands_kernel<<<1, 32>>>(h.score, h.id, d_loc, 8);
#else
        rt_lm_head_pack_arg_cands_kernel<<<1, 32>>>(h.score, h.id, d_loc, 8, nullptr, sink_rows);
#endif
    }, 1000));
    std::printf("time bf16 argmax M=8 %.2f us\n", time_us([&] {
        rt_lm_head_local_argmax_kernel<<<8, 256>>>(h.logits, h.seeds, h.pos, h.temps, h.score, h.id, 8, V, 0); }, 100));
    for (const int rows : {8, L}) std::printf("time latent norm rows=%d %.3f us\n", rows, time_us([&] {
#ifdef QUARANTINE_BASELINE
        rt_rmsnorm_bf16_inplace_kernel<<<rows, 256>>>(d_lat, d_nw, pack::DTYPE_BF16, rows, D, kRmsNormEps);
#else
        rt_rmsnorm_bf16_inplace_kernel<<<rows, 256>>>(d_lat, d_nw, pack::DTYPE_BF16, rows, D, kRmsNormEps,
                                                      rows > 8 ? word : nullptr, nullptr, 5);
#endif
    }, 200));
    test_router(true);
    return 0;
    }
    test_router(false);
    test_gemv_routers(false);
#ifndef QUARANTINE_BASELINE
    auto* d_loc = dev<DistributedArgmaxCandidate>(64);
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    uint32_t* row_fault = pin<uint32_t>(64);
    int checks = 0;
    for (const int M : {1, 6, 8, 16, 20, 48}) for (int kind = 0; kind < 4; ++kind) for (const int r : {0, M / 2, M - 1}) {
        auto bad = x;
        if (kind == 3) std::fill_n(bad.begin() + size_t(r) * K, K, __float2bfloat16(0.f));
        else bad[size_t(r) * K + 4321] = __float2bfloat16(kind == 0 ? nan : kind == 1 ? inf : -inf);
        put(h.X, bad);
        rt_row_fault_kernel<<<M, 256>>>(h.X, row_fault, M, K);
        for (int path = 0; path < 2; ++path) {
            path ? h.cert(M) : h.bf16(M);
            const auto s = get(h.score, M); const auto id = get(h.id, M);
            for (int m = 0; m < M; ++m) {
                REQUIRE(id[m] >= 0 && id[m] < V);
                REQUIRE(row_fault[m] == (m == r ? 1u : 0u));
                if (m == r) {
                    // The BF16 path sees finite (zero) logits for an all-zero row.
                    if (path == 1 || kind < 3) REQUIRE(numeric_guard::score_faulted(s[m]));
                } else {
                    REQUIRE(!numeric_guard::score_faulted(s[m]));
                    REQUIRE(std::memcmp(&s[m], &clean_s[M][m], 8) == 0 && id[m] == clean_i[M][m]);
                }
                ++checks;
            }
        }
    }
    // One NaN logit, greedy and sampled, on one rank; then the in-graph and prompt reductions.
    put(h.X, x); h.bf16(8);
    auto lg = get(h.logits, size_t(8) * V);
    auto* d_gather = dev<DistributedArgmaxCandidate>(32);
    for (int rank = 0; rank < 4; ++rank) for (const int r : {0, 1, 2}) {
        std::vector<DistributedArgmaxCandidate> all(32);
        for (int k = 0; k < 4; ++k) {
            auto l2 = lg;
            if (k == rank) l2[size_t(r) * V + 31000] = nan;
            put(h.logits, l2);
            rt_lm_head_local_argmax_kernel<<<8, 256>>>(h.logits, h.seeds, h.pos, h.temps, h.score, h.id, 8, V, k * V);
            rt_lm_head_pack_arg_cands_kernel<<<1, 32>>>(h.score, h.id, d_loc, 8);
            const auto c = get(d_loc, 8);
            std::copy(c.begin(), c.end(), all.begin() + k * 8);
        }
        put(d_gather, all);
        rt_lm_head_reduce4_argmax_kernel<<<1, 32>>>(d_gather, d_loc, 8);
        const auto win = get(d_loc, 8);
        for (int m = 0; m < 8; ++m) REQUIRE(numeric_guard::score_faulted(win[m].score) == (m == r));
        for (int self = 0; self < 4; ++self) {
            const DistributedArgmaxCandidate g[4] = {all[r], all[8 + r], all[16 + r], all[24 + r]};
            REQUIRE(numeric_guard::score_faulted(p36a::prompt_winner(g, self).score));
        }
        checks += 12;
    }
    // Prompt path: the sticky slot word overrides a healthy score, a clear word does not.
    h.cert(1);
    for (const uint32_t v : {0u, 1u}) {
        word[9] = v;
        rt_lm_head_pack_arg_cands_kernel<<<1, 32>>>(h.score, h.id, d_loc, 1, word + 9);
        const auto c = get(d_loc, 1);
        REQUIRE(numeric_guard::score_faulted(c[0].score) == (v != 0u));
        if (!v) REQUIRE(std::memcmp(&c[0].score, &clean_s[1][0], 8) == 0);
    }
    // Decode: a row the router reported overrides its score, the others keep theirs.
    h.cert(8);
    std::memset(row_fault, 0, 64 * 4);
    row_fault[3] = 1u;
    rt_lm_head_pack_arg_cands_kernel<<<1, 32>>>(h.score, h.id, d_loc, 8, nullptr, row_fault);
    const auto rows8 = get(d_loc, 8);
    for (int m = 0; m < 8; ++m) {
        REQUIRE(numeric_guard::score_faulted(rows8[m].score) == (m == 3));
        if (m != 3) REQUIRE(std::memcmp(&rows8[m].score, &clean_s[8][m], 8) == 0);
    }
    // Latent norm: only the owner of a bad row is marked, and good rows keep their bits.
    auto* d_map = dev<int32_t>(L);
    std::vector<int32_t> map(L);
    for (int m = 0; m < L; ++m) map[m] = (m / 256) * 7; // slots 0,7,..,49
    put(d_map, map);
    for (const float v : {nan, inf, -inf}) for (const int r : {0, 300, L - 1}) for (int mapped = 0; mapped < 2; ++mapped) {
        auto bad = lat; bad[size_t(r) * D + 17] = __float2bfloat16(v);
        put(d_lat, bad);
        std::memset(word, 0, kMaxSlots * 4);
        rt_rmsnorm_bf16_inplace_kernel<<<L, 256>>>(d_lat, d_nw, pack::DTYPE_BF16, L, D, kRmsNormEps,
                                                   word, mapped ? d_map : nullptr, 5);
        const auto out = get(d_lat, bad.size());
        for (int s = 0; s < kMaxSlots; ++s) REQUIRE(word[s] == (s == (mapped ? map[r] : 5) ? 1u : 0u));
        for (int m = 0; m < L; ++m) if (m != r) REQUIRE(std::memcmp(&out[size_t(m) * D], &lat_clean[size_t(m) * D], D * 2) == 0);
        ++checks;
    }
    // 2:1 pooling writes only rows at odd positions. NaN left over in the other rows is no fault; NaN in a
    // pooled row is, and belongs to that row's slot.
    auto* d_pos = dev<int32_t>(L);
    for (const int first : {26015, 26016}) for (const int real : {-1, 1, 300, 301, L - 1}) for (int mapped = 0; mapped < 2; ++mapped) {
        std::vector<int32_t> pos(L);
        auto bad = lat;
        for (int m = 0; m < L; ++m) {
            pos[m] = first + m;
            if ((pos[m] & 1) == 0) for (int d = 0; d < D; ++d) bad[size_t(m) * D + d] = __float2bfloat16(d & 1 ? nan : inf);
        }
        if (real >= 0) bad[size_t(real) * D + 17] = __float2bfloat16(nan);
        const bool want = real >= 0 && (pos[real] & 1) != 0;
        put(d_lat, bad); put(d_pos, pos);
        std::memset(word, 0, kMaxSlots * 4);
        rt_rmsnorm_bf16_inplace_kernel<<<L, 256>>>(d_lat, d_nw, pack::DTYPE_BF16, L, D, kRmsNormEps,
                                                   word, mapped ? d_map : nullptr, 5, d_pos);
        const auto out = get(d_lat, bad.size());
        for (int s = 0; s < kMaxSlots; ++s) REQUIRE(word[s] == (want && s == (mapped ? map[real] : 5) ? 1u : 0u));
        for (int m = 0; m < L; ++m)
            if ((pos[m] & 1) && m != real) REQUIRE(std::memcmp(&out[size_t(m) * D], &lat_clean[size_t(m) * D], D * 2) == 0);
        ++checks;
    }
    std::printf("quarantine checks passed: %d\n", checks);
#endif
    return 0;
}
} // namespace
} // namespace ds41::runtime

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "gemv" || mode == "bench-gemv") { ds41::runtime::test_gemv_routers(mode != "gemv"); return 0; }
    return ds41::runtime::run(mode == "bench");
}
