// tests/test_offload_router_pred_gpu.cu — the next-layer guesses of the GPU against their host twin
//
// `launch_nvme_predict_next_layer_cold` for layer L+1, then for L+2 on the same stream
// (DS41_OFFLOAD_ROUTER_PRED_REACH=2). After each, the hint in the doorbell must be what `predict_host` and
// `merge_hint` make of the same scores: also when one of the layers has no guess and an old hint is still there.

#include "ds41_nvme_router_pred.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace rp = ds41::router_pred;
using ds41::tp2::Tp2DoorbellAbi;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
#define CU(c) CHECK((c) == cudaSuccess)

// DS41_OFFLOAD_PREFILL_AHEAD: the votes from the quantized rows against the same scores counted on the host, and the
// rows against the router kernel on dequantized ones.
void test_prefill_guess(const __nv_bfloat16* d_gate, const float* d_bias, const std::vector<float>& bias, int I, cudaStream_t st) {
    constexpr int E = ds41::kNumRoutedExperts, H = ds41::kHiddenSize, kRows = 128;
    std::mt19937 rng(12u);
    std::vector<uint8_t> act(size_t(kRows) * H), scale(size_t(kRows) * H / 32);
    uint8_t *d_act, *d_scale;
    __nv_bfloat16* d_x;
    float* d_raw;
    uint32_t* value;
    CU(cudaMalloc(&d_act, act.size()));
    CU(cudaMalloc(&d_scale, scale.size()));
    CU(cudaMalloc(&d_x, act.size() * 2));
    CU(cudaMalloc(&d_raw, size_t(kRows) * E * 4));
    CU(cudaHostAlloc(&value, E * 4, cudaHostAllocDefault));
    for (const int rows : {1, 15, 16, 17, 40, 127, 128}) {
        for (auto& v : act) do v = uint8_t(rng()); while ((v & 0x7Fu) == 0x7Fu); // no NaN
        for (auto& v : scale) v = uint8_t(120u + rng() % 6u);
        CU(cudaMemcpy(d_act, act.data(), act.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_scale, scale.data(), scale.size(), cudaMemcpyHostToDevice));
        std::fill(value, value + E, 0xFFFFFFFFu);
        CU(rp::launch_prefill_guess(d_act, d_scale, rows, d_gate, d_bias, ds41::pack::DTYPE_F32, I, d_x, d_raw, value, st));
        CU(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> x(size_t(rows) * H);
        std::vector<float> raw(size_t(rows) * E);
        CU(cudaMemcpy(x.data(), d_x, x.size() * 2, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(raw.data(), d_raw, raw.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < x.size(); ++i) {
            const int      e = (act[i] >> 3) & 15, m = act[i] & 7;
            const float    a = e == 0 ? std::ldexp(float(m), -9) : std::ldexp(1.0f + float(m) / 8.0f, e - 7);
            const float    v = std::ldexp((act[i] & 0x80u) != 0u ? -a : a, int(scale[i >> 5]) - 127);
            CHECK(__bfloat162float(x[i]) == v); // four significant bits: exact in bf16
        }
        std::vector<uint32_t> want(E, 0u);
        for (int m = 0; m < rows; ++m) {
            int32_t top[ds41::kTopK];
            rp::row_top6(raw.data() + size_t(m) * E, bias.data(), top);
            for (int k = 0; k < ds41::kTopK; ++k) if (top[k] >= 0) want[size_t(top[k])] += rp::place_value(k);
        }
        CHECK(std::equal(want.begin(), want.end(), value));
    }
    std::printf("PASS prefill guess\n");
}

int main() {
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

    test_prefill_guess(d_gate, d_bias, bias, I, st);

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
