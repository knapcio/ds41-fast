// tests/test_numeric_quarantine_gpu.cu - numerical quarantine on a single GB10.
//
//   1. A row with NaN, +Inf, -Inf or an all-zero hidden state reports the fault score from the
//      certified INT8 head and from the BF16 argmax; every other row keeps its clean bits.
//   2. A NaN logit on one rank's shard wins the in-graph 4-rank argmax and the prompt gather.
//   3. The compressed-KV RMSNorm marks exactly the slot that owns a NaN/Inf row and leaves the
//      normalized rows unchanged.
//   4. rt_row_fault_kernel (block/token verification) flags the same rows.
//   5. Prints hashes. Built with -DQUARANTINE_BASELINE against the tree without the change, they
//      must match.
// With the argument `bench` it only measures the changed kernels; compare with the baseline build.
#include "../src/ds41_tp4_runtime.cu"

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
    std::printf("time rescore_final+pack M=8 %.3f us\n", time_us([&] {
#ifdef QUARANTINE_BASELINE
        rt_cert_int8_rescore_final_kernel<<<8, 32>>>(h.coarse, reinterpret_cast<int32_t*>(h.coarse + 8 * 48), h.score, h.id, 8, 48, 0);
#else
        rt_cert_int8_rescore_final_kernel<<<8, 32>>>(h.coarse, reinterpret_cast<int32_t*>(h.coarse + 8 * 48), h.score, h.id, 8, 48, 0, h.xn);
#endif
        rt_lm_head_pack_arg_cands_kernel<<<1, 32>>>(h.score, h.id, d_loc, 8);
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
    return 0;
    }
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
    std::printf("quarantine checks passed: %d\n", checks);
#endif
    return 0;
}
} // namespace
} // namespace ds41::runtime

int main(int argc, char** argv) { return ds41::runtime::run(argc > 1 && !std::strcmp(argv[1], "bench")); }
