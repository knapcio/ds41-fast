// tests/test_non_bos_guard_gpu.cu - DS41_NON_BOS_GUARD in the per-row router, on a single GB10.
//
// The scores put the BOS experts on top in every row. Checked for every masked layer, F32 and BF16 bias,
// whole chunks and the shards of four ranks (block and cyclic row maps), with and without image rows:
//   1. Without the guard's pointers the router takes the BOS experts, so the scores do test something.
//   2. The row at position 0 gets the experts and weights of the unmasked bias, bit for bit.
//   3. No other row gets a BOS expert, and all of them equal a run with only the masked bias.
#include "../src/ds41_tp4_runtime.cu"

namespace ds41::runtime {
namespace {
#define REQUIRE(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
#define CU(e) REQUIRE((e) == cudaSuccess)

constexpr int kRows = 64, E = kNumRoutedExperts;

template <class T> T* put(const std::vector<T>& h) {
    T* p = nullptr;
    CU(cudaMalloc(&p, h.size() * sizeof(T)));
    CU(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

struct Out {
    std::vector<int32_t> ids;
    std::vector<float> w;
    bool row_equal(int m, const Out& o, int om) const {
        return std::memcmp(&ids[size_t(m) * kTopK], &o.ids[size_t(om) * kTopK], sizeof(int32_t) * kTopK) == 0 &&
               std::memcmp(&w[size_t(m) * kTopK], &o.w[size_t(om) * kTopK], sizeof(float) * kTopK) == 0;
    }
};

struct Bias { void *pack, *masked; uint32_t dtype; };

Out route(const float* scores, int M, const Bias& text, bool masked, const Bias* vl, const uint8_t* image,
          const uint8_t* bos, int base = 0, int stride = 1) {
    int32_t* ids = nullptr;
    float* w = nullptr;
    CU(cudaMalloc(&ids, sizeof(int32_t) * size_t(M) * kTopK));
    CU(cudaMalloc(&w, sizeof(float) * size_t(M) * kTopK));
    rt_router_topk6_canonical_kernel<<<M, 32>>>(
        scores, masked ? text.masked : text.pack, text.dtype, ids, w, M, nullptr, kSpMoeAgRowBytes,
        vl ? (masked ? vl->masked : vl->pack) : nullptr, vl ? vl->dtype : 0u, vl ? image : nullptr, base, stride, nullptr,
        bos ? text.pack : nullptr, bos ? text.dtype : 0u, bos);
    CU(cudaPeekAtLastError());
    Out o{std::vector<int32_t>(size_t(M) * kTopK), std::vector<float>(size_t(M) * kTopK)};
    CU(cudaMemcpy(o.ids.data(), ids, o.ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(o.w.data(), w, o.w.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(ids);
    cudaFree(w);
    return o;
}

bool has_bos_expert(const Out& o, int m, int layer) {
    for (int k = 0; k < kTopK; ++k)
        for (const auto& e : non_bos::kExperts)
            if (e.layer == layer && e.expert == o.ids[size_t(m) * kTopK + k]) return true;
    return false;
}

Bias make_bias(uint32_t dtype, int layer, float shift) {
    std::vector<uint8_t> h(non_bos::bias_bytes(dtype));
    for (int e = 0; e < E; ++e) {
        const float v = shift * static_cast<float>((e * 37) % 101) / 101.0f;
        if (dtype == pack::DTYPE_F32) {
            std::memcpy(&h[size_t(e) * 4], &v, 4);
        } else {
            const __nv_bfloat16 b = __float2bfloat16(v);
            std::memcpy(&h[size_t(e) * 2], &b, 2);
        }
    }
    std::vector<uint8_t> m = h;
    REQUIRE(non_bos::mask_bias(m.data(), dtype, layer) == non_bos::count_for_layer(layer));
    return {put(h), put(m), dtype};
}

int run() {
    int checks = 0;
    uint32_t rng = 12345u;
    for (int layer = 0; layer < non_bos::kLayers; ++layer) {
        if (non_bos::count_for_layer(layer) == 0) continue;
        std::vector<float> s(size_t(kRows) * E);
        for (float& v : s) {
            rng = rng * 1664525u + 1013904223u;
            v = static_cast<float>(rng >> 8) / 16777216.0f;
        }
        for (int m = 0; m < kRows; ++m)
            for (const auto& e : non_bos::kExperts)
                if (e.layer == layer) s[size_t(m) * E + e.expert] = 6.0f + 0.01f * static_cast<float>(m);
        const float* scores = put(s);
        std::vector<uint8_t> image(kRows, 0u);
        for (int m = 0; m < kRows; m += 3) image[size_t(m)] = 1u; // row 0 too: BOS wins over the image bias
        const uint8_t* d_image = put(image);
        for (uint32_t dtype : {pack::DTYPE_F32, pack::DTYPE_BF16}) {
            const Bias text = make_bias(dtype, layer, 0.05f), vl = make_bias(dtype, layer, -0.4f);
            for (const Bias* v : {static_cast<const Bias*>(nullptr), &vl}) {
                const Out plain = route(scores, kRows, text, false, nullptr, nullptr, nullptr);
                const Out masked = route(scores, kRows, text, true, v, d_image, nullptr);
                for (int m = 0; m < kRows; ++m) REQUIRE(has_bos_expert(plain, m, layer) && !has_bos_expert(masked, m, layer));
                for (int bos_row : {0, 5, kRows - 1}) {
                    std::vector<uint8_t> bos(kRows, 0u);
                    bos[size_t(bos_row)] = 1u;
                    const uint8_t* d_bos = put(bos);
                    const Out all = route(scores, kRows, text, true, v, d_image, d_bos);
                    for (int m = 0; m < kRows; ++m) REQUIRE(all.row_equal(m, m == bos_row ? plain : masked, m));
                    for (int stride : {1, 4}) {
                        for (int r = 0; r < 4; ++r) { // the rows of one rank, packed as the router gets them
                            const int n = kRows / 4, base = stride == 1 ? r * n : r;
                            std::vector<float> part(size_t(n) * E);
                            for (int i = 0; i < n; ++i)
                                std::memcpy(&part[size_t(i) * E], &s[size_t(base + i * stride) * E], sizeof(float) * E);
                            float* d_part = put(part);
                            const Out shard = route(d_part, n, text, true, v, d_image, d_bos, base, stride);
                            for (int i = 0; i < n; ++i) REQUIRE(shard.row_equal(i, all, base + i * stride));
                            cudaFree(d_part);
                            ++checks;
                        }
                    }
                    cudaFree(const_cast<uint8_t*>(d_bos));
                }
            }
            for (const Bias& b : {text, vl}) { cudaFree(b.pack); cudaFree(b.masked); }
        }
        cudaFree(const_cast<float*>(scores));
        cudaFree(const_cast<uint8_t*>(d_image));
    }
    REQUIRE(checks == 19 * 2 * 2 * 3 * 8);
    std::printf("test_non_bos_guard_gpu OK: %d shards\n", checks);
    return 0;
}
} // namespace
} // namespace ds41::runtime

int main() { return ds41::runtime::run(); }
