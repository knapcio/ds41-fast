// tests/test_offload_router_pred_gpu.cu — the next-layer guesses of the GPU against their host twin
//
// `launch_nvme_predict_next_layer_cold` for layer L+1, then for L+2 on the same stream
// (DS41_OFFLOAD_ROUTER_PRED_REACH=2). After each, the hint in the doorbell must be what `predict_host` and
// `merge_hint` make of the same scores: also when one of the layers has no guess and an old hint is still there.
//
// DS41_OFFLOAD_DOORBELL_FIRST: at the expert widths of one and two nodes, the router alone and the shared expert alone
// beside the top-6/CSR kernel leave the same bytes as their common grid, for 1 to 32 rows.

#include "ds41_nvme_router_pred.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace rp = ds41::router_pred;
using ds41::tp2::Tp2DoorbellAbi;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
#define CU(c) CHECK((c) == cudaSuccess)

// Random finite E4M3 values, or scales 2^-7 .. 2^-4.
static uint8_t* random_bytes(size_t n, bool scales, std::mt19937& rng) {
    std::vector<uint8_t> h(n);
    for (auto& v : h) {
        const uint32_t r = uint32_t(rng());
        v = scales ? uint8_t(120u + (r & 3u)) : uint8_t((r & 0x80u) | ((4u + ((r >> 8) & 3u)) << 3) | (r & 7u));
    }
    uint8_t* d = nullptr;
    CU(cudaMalloc(&d, n));
    CU(cudaMemcpy(d, h.data(), n, cudaMemcpyHostToDevice));
    return d;
}

static void test_doorbell_first(int width, std::mt19937& rng) {
    namespace df = ds41::decode_fused;
    constexpr int E = ds41::kNumRoutedExperts, H = ds41::kHiddenSize, K = ds41::kTopK, kMaxM = 32;
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<__nv_bfloat16> hx(size_t(kMaxM) * H), hg(size_t(E) * H);
    std::vector<float> hb(E);
    for (auto& v : hx) v = __float2bfloat16(gauss(rng));
    for (auto& v : hg) v = __float2bfloat16(0.02f * gauss(rng));
    for (auto& v : hb) v = 0.05f * gauss(rng);
    __nv_bfloat16 *x, *gate;
    float* bias;
    CU(cudaMalloc(&x, hx.size() * 2));
    CU(cudaMalloc(&gate, hg.size() * 2));
    CU(cudaMalloc(&bias, hb.size() * 4));
    CU(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(gate, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(bias, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
    const size_t w = size_t(width) * H;
    const uint8_t *a = random_bytes(size_t(kMaxM) * H, false, rng), *sa = random_bytes(size_t(kMaxM) * H / 32, true, rng);
    const uint8_t *w1 = random_bytes(w, false, rng), *s1 = random_bytes(w / 1024, true, rng);
    const uint8_t *w3 = random_bytes(w, false, rng), *s3 = random_bytes(w / 1024, true, rng);
    uint32_t *arrive, *ctr;
    CU(cudaMalloc(&arrive, size_t(width / 32) * 4));
    CU(cudaMalloc(&ctr, 64 * 4));
    CU(cudaMemset(arrive, 0, size_t(width / 32) * 4));
    CU(cudaMemset(ctr, 0, 64 * 4));
    // Everything that is compared, one block: scores, W1/W3 sums, FP8 output, its scales, ids, weights and the CSR.
    const size_t part[] = {size_t(kMaxM) * E * 4, size_t(2 * kMaxM) * width * 4, size_t(kMaxM) * width, size_t(kMaxM) * width / 32,
                           size_t(kMaxM) * K * 4, size_t(kMaxM) * K * 4, size_t(E) * 4, size_t(E + 1) * 4, size_t(kMaxM) * K * 4,
                           size_t(kMaxM) * K * 4, size_t(kMaxM) * K * 4, size_t(kMaxM) * K, 4};
    constexpr int kParts = int(sizeof(part) / sizeof(part[0]));
    size_t at[kParts + 1] = {};
    for (int i = 0; i < kParts; ++i) at[i + 1] = (at[i] + part[i] + 255) / 256 * 256;
    uint8_t* out;
    CU(cudaMalloc(&out, at[kParts]));
    cudaStream_t s, side;
    cudaEvent_t fork, join;
    CU(cudaStreamCreate(&s));
    CU(cudaStreamCreate(&side));
    CU(cudaEventCreate(&fork));
    CU(cudaEventCreate(&join));

    const auto f32 = [&](int i) { return reinterpret_cast<float*>(out + at[i]); };
    const auto i32 = [&](int i) { return reinterpret_cast<int32_t*>(out + at[i]); };
    const auto csr = [&](int m) {
        CU(df::launch_router_topk6_csr_p15i(f32(0), bias, ds41::pack::DTYPE_F32, i32(4), f32(5), i32(6), i32(7), i32(8), f32(9),
                                            i32(10), out + at[11], i32(12), ctr, m, s));
    };
    const auto read = [&]() {
        CU(cudaStreamSynchronize(side));
        CU(cudaStreamSynchronize(s));
        std::vector<uint8_t> h(at[kParts]);
        CU(cudaMemcpy(h.data(), out, h.size(), cudaMemcpyDeviceToHost));
        CU(cudaMemsetAsync(out, 0xCC, at[kParts], s));
        CU(cudaStreamSynchronize(s));
        return h;
    };
    (void)read();
    std::vector<uint8_t> first;
    for (int m = 1; m <= kMaxM; ++m) {
        CU(df::launch_binv_cosched_shared_w1w3_plus_router_gemv_p17e(a, sa, w1, s1, w3, s3, f32(1), arrive, out + at[2], out + at[3],
                                                                     width, x, gate, f32(0), m, H, s));
        csr(m);
        const auto grid = read();
        // `early`: the shared expert starts behind the scores, else behind the CSR as with the request of a layer.
        for (const bool early : {false, true}) {
            const auto shared = [&]() {
                CU(cudaEventRecord(fork, s));
                CU(cudaStreamWaitEvent(side, fork, 0));
                CU(df::launch_shared_w1w3_swiglu_quant_p12(a, sa, w1, s1, w3, s3, f32(1), arrive, out + at[2], out + at[3], m, width, H, side));
                CU(cudaEventRecord(join, side));
            };
            CU(df::launch_binv_router_only_gemv_p17e(x, gate, f32(0), m, width, H, s));
            if (early) shared();
            csr(m);
            if (!early) shared();
            CU(cudaStreamWaitEvent(s, join, 0));
            const auto split = read();
            for (int i = 0; i < kParts; ++i) {
                if (std::memcmp(grid.data() + at[i], split.data() + at[i], part[i]) == 0) continue;
                std::fprintf(stderr, "FAIL doorbell first: width %d, %d rows, output %d differs\n", width, m, i);
                std::exit(1);
            }
        }
        if (m == 1) first = grid;
        else CHECK(std::memcmp(first.data() + at[2], grid.data() + at[2], size_t(width)) == 0); // a row does not depend on m
    }
    CHECK(size_t(std::count(first.begin() + long(at[2]), first.begin() + long(at[2]) + width, uint8_t(0xCC))) < size_t(width) / 4);
    for (void* p : {(void*)x, (void*)gate, (void*)bias, (void*)a, (void*)sa, (void*)w1, (void*)s1, (void*)w3, (void*)s3, (void*)arrive,
                    (void*)ctr, (void*)out}) CU(cudaFree(p));
    CU(cudaEventDestroy(fork));
    CU(cudaEventDestroy(join));
    CU(cudaStreamDestroy(side));
    CU(cudaStreamDestroy(s));
    std::printf("PASS doorbell first: width %d, 1 to %d rows, 0 bytes differ\n", width, kMaxM);
}

int main() {
    for (const int w : {1, 2}) {
        std::mt19937 rng(uint32_t(40 + w));
        test_doorbell_first(ds41::tp::NvmeOffloadSpec::for_world(w).inter_per_rank, rng);
    }
    constexpr int E = ds41::kNumRoutedExperts, H = ds41::kHiddenSize, kL = 7;
    constexpr uint32_t kL2 = ds41::tp2::kTp2DoorbellLookaheadLayer2;
    const int I = ds41::tp::NvmeOffloadSpec::for_world(1).inter_per_rank;
    std::mt19937 rng(11u);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<__nv_bfloat16> x(size_t(rp::kMaxRows) * H), gate(size_t(2) * E * H);
    std::vector<float> bias(size_t(2) * E);
    for (auto& v : gate) v = __float2bfloat16(0.02f * gauss(rng));
    for (auto& v : bias) v = 0.05f * gauss(rng);
    __nv_bfloat16 *d_x, *d_gate;
    float *d_bias, *d_raw;
    const uint8_t** d_hot;
    uint64_t* d_seq;
    ds41::cold_shield::Rows* d_shield;
    Tp2DoorbellAbi* db;
    CU(cudaMalloc(&d_x, x.size() * 2));
    CU(cudaMalloc(&d_gate, gate.size() * 2));
    CU(cudaMalloc(&d_bias, bias.size() * 4));
    CU(cudaMalloc(&d_raw, size_t(rp::kMaxRows) * E * 4));
    CU(cudaMalloc(&d_hot, size_t(2) * E * 8));
    CU(cudaMalloc(&d_seq, 8));
    CU(cudaMalloc(&d_shield, sizeof(*d_shield)));
    CU(cudaHostAlloc(&db, sizeof(*db), cudaHostAllocMapped));
    std::memset(static_cast<void*>(db), 0, sizeof(*db));
    CU(cudaMemcpy(d_gate, gate.data(), gate.size() * 2, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_bias, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice));
    cudaStream_t st;
    CU(cudaStreamCreate(&st));

    int only_second = 0, only_next = 0, both = 0, none = 0, filled = 0;
    uint64_t seq = 100u, line = 0u;
    for (int trial = 0; trial < 1500; ++trial) {
        const int      M = 1 + trial % rp::kMaxRows;
        const uint32_t K = 1u + uint32_t(rng() % rp::kMaxCandidates);
        for (int i = 0; i < M * H; ++i) x[size_t(i)] = __float2bfloat16(gauss(rng));
        // From no expert to every expert in RAM, for each of the two layers.
        std::vector<const uint8_t*> hot(size_t(2) * E, nullptr);
        for (int l = 0; l < 2; ++l) {
            const uint32_t share = (rng() % 4u == 0u) ? 100u : 60u + uint32_t(rng() % 40u);
            for (int e = 0; e < E; ++e) {
                if (rng() % 100u < share) hot[size_t(l) * E + size_t(e)] = reinterpret_cast<const uint8_t*>(uintptr_t(4096));
            }
        }
        ds41::cold_shield::Rows shield{};
        if (M > 1 && M <= ds41::cold_shield::kMaxRows && trial % 3 == 0) {
            shield.rows = M;
            shield.live = 1 + int(rng() % uint32_t(M));
        }
        ++seq;
        CU(cudaMemcpy(d_x, x.data(), size_t(M) * H * 2, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_hot, hot.data(), hot.size() * 8, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_seq, &seq, 8, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_shield, &shield, sizeof(shield), cudaMemcpyHostToDevice));

        rp::Prediction guess[2]{};
        for (int l = 0; l < 2; ++l) {
            const uint64_t before = db->prefetch_seq;
            CU(rp::launch_nvme_predict_next_layer_cold(d_x, d_gate + size_t(l) * E * H, d_bias + size_t(l) * E,
                                                       ds41::pack::DTYPE_F32, d_hot + size_t(l) * E, d_seq, db, d_raw,
                                                       kL + 1 + l, M, I, K, st, d_shield, /*second=*/l == 1));
            CU(cudaStreamSynchronize(st));
            std::vector<float> raw(size_t(M) * E);
            CU(cudaMemcpy(raw.data(), d_raw, raw.size() * 4, cudaMemcpyDeviceToHost));
            guess[l] = rp::predict_host(raw.data(), bias.data() + size_t(l) * E, M, K,
                                        [&](uint16_t e) { return hot[size_t(l) * E + e] != nullptr; }, shield);
            CHECK(db->prefetch_seq == before + (guess[l].count > 0u ? 2u : 0u));

            uint32_t want[rp::kMaxCandidates]{};
            const uint32_t n = rp::merge_hint(guess[0], guess[1], K, kL2, want);
            if (n == 0u) { // nothing to say: the old hint stays, and its request number gives it away
                CHECK(db->prefetch_after_seq == line);
                continue;
            }
            line = seq;
            CHECK(db->prefetch_after_seq == seq && db->prefetch_layer == uint32_t(kL + 1) && db->prefetch_count == n);
            uint64_t bm[ds41::tp2::kTp2DoorbellBitmapWords]{};
            for (uint32_t i = 0u; i < n; ++i) {
                CHECK(db->prefetch_eids[i] == want[i]);
                if ((want[i] & kL2) == 0u) bm[want[i] >> 6u] |= 1ULL << (want[i] & 63u);
            }
            CHECK(std::memcmp(db->prefetch_bm, bm, sizeof(bm)) == 0);
        }
        const bool a = guess[0].count > 0u, b = guess[1].count > 0u;
        ++(a ? (b ? both : only_next) : (b ? only_second : none));
        filled += a && b && guess[0].count < K;
    }
    CHECK(only_second > 20 && only_next > 20 && both > 20 && none > 20 && filled > 20);
    CHECK(db->fault == 0u);
    std::printf("PASS test_offload_router_pred_gpu: both %d (%d share a hint), next only %d, second only %d, none %d\n",
                both, filled, only_next, only_second, none);
    return 0;
}
