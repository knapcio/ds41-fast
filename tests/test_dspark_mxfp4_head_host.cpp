#include "ds41_dspark_mxfp4_head.hpp"
#include "ds41_decode_graph.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#define REQUIRE(cond) do {                                                           \
    if (!(cond)) {                                                                   \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)

namespace {

using namespace ds41::dspark_mxfp4_head;

void test_env_and_mode() {
    REQUIRE(parse_mode_str(nullptr) == Mode::Off);
    REQUIRE(parse_mode_str("") == Mode::Off);
    REQUIRE(parse_mode_str("0") == Mode::Off);
    REQUIRE(parse_mode_str("-1") == Mode::Off);
    REQUIRE(parse_mode_str("1") == Mode::Refine1024Top2);
    REQUIRE(parse_mode_str("2") == Mode::Refine512Top2);
    REQUIRE(parse_mode_str("3") == Mode::Pure);
    REQUIRE(parse_mode_str("99") == Mode::Refine1024Top2);

    REQUIRE(!is_enabled(Mode::Off));
    REQUIRE(is_enabled(Mode::Refine1024Top2));
    REQUIRE(is_enabled(Mode::Refine512Top2));
    REQUIRE(is_enabled(Mode::Pure));

    REQUIRE(!needs_bf16_refine(Mode::Off));
    REQUIRE(needs_bf16_refine(Mode::Refine1024Top2));
    REQUIRE(needs_bf16_refine(Mode::Refine512Top2));
    REQUIRE(!needs_bf16_refine(Mode::Pure));

    // Startup agreement tag MUST be 0 when off (zero impact on v0.8.0 stock digest)
    REQUIRE(startup_proto_tag(Mode::Off) == 0ULL);
    REQUIRE(startup_proto_tag(Mode::Refine1024Top2) != 0ULL);
    REQUIRE(startup_proto_tag(Mode::Refine1024Top2) != startup_proto_tag(Mode::Refine512Top2));
    REQUIRE(startup_proto_tag(Mode::Refine512Top2) != startup_proto_tag(Mode::Pure));
    REQUIRE(startup_proto_tag(Mode::Refine1024Top2) != startup_proto_tag(Mode::Pure));
}

void test_shape_and_bytes() {
    REQUIRE(can_launch(5, 32320, 5120, false));
    REQUIRE(can_launch(7, 32320, 5120, false));
    REQUIRE(can_launch(1, 32320, 5120, false));
    REQUIRE(can_launch(16, 32320, 5120, false));
    REQUIRE(!can_launch(0, 32320, 5120, false));
    REQUIRE(!can_launch(17, 32320, 5120, false));
    REQUIRE(!can_launch(5, 32320, 5120, true));  // res16_fuse_in_head excluded
    REQUIRE(!can_launch(5, 32328, 5120, false)); // N not multiple of 16
    REQUIRE(!can_launch(5, 32320, 512, false));  // K not multiple of 1024

    REQUIRE(weight_bytes(32320, 5120) == 82739200u);
    REQUIRE(scale_bytes(32320, 5120) == 5171200u);
    REQUIRE(weight_bytes(32320, 5120) + scale_bytes(32320, 5120) == 87910400u);
}

void test_tiled_pack_dequant_exact() {
    constexpr int N = 32;
    constexpr int K = 1024;
    std::vector<float> src(N * K, 0.0f);

    // Populate exact E2M1 grid values (including +-0.5 subnormals) at realistic LM head scale 2^-5 = 1/32
    static constexpr float kGrid[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const float sc = 1.0f / 32.0f; // UE8M0 = 122
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            src[size_t(n) * K + k] = kGrid[(n * 7 + k) & 15] * sc;
        }
    }

    std::vector<uint8_t> w4, s4;
    REQUIRE(pack_matrix_f32_host(src.data(), N, K, w4, s4));
    REQUIRE(w4.size() == weight_bytes(N, K));
    REQUIRE(s4.size() == scale_bytes(N, K));

    std::vector<float> rec;
    dequant_matrix_host(w4.data(), s4.data(), N, K, rec);
    REQUIRE(rec.size() == src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        REQUIRE(std::fabs(rec[i] - src[i]) < 1e-6f);
    }

    // Verify all tiled byte offsets cover [0, w4.size()) bijectively (each byte hit twice: even+odd k)
    std::vector<int> hits(w4.size(), 0);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const size_t off = tiled_w4_byte_offset(n, k, K);
            REQUIRE(off < w4.size());
            ++hits[off];
        }
    }
    for (int h : hits) REQUIRE(h == 2);

    // Verify scale overflow (> 128, i.e., |w| > 12.0) fails closed cleanly
    std::vector<float> big = src;
    big[0] = 25.0f; // requires scale >= 2^3 -> UE8M0 = 130 > 128
    REQUIRE(!pack_matrix_f32_host(big.data(), N, K, w4, s4));
    REQUIRE(w4.empty() && s4.empty());

    // Verify NaN and +-Inf weights fail closed cleanly (never silently encoded as E2M1 code 7)
    std::vector<float> with_nan = src;
    with_nan[17 * K + 513] = std::numeric_limits<float>::quiet_NaN();
    REQUIRE(!pack_matrix_f32_host(with_nan.data(), N, K, w4, s4));
    REQUIRE(w4.empty() && s4.empty());

    std::vector<float> with_inf = src;
    with_inf[5 * K + 31] = std::numeric_limits<float>::infinity();
    REQUIRE(!pack_matrix_f32_host(with_inf.data(), N, K, w4, s4));
    REQUIRE(w4.empty() && s4.empty());

    std::vector<float> with_ninf = src;
    with_ninf[31 * K + K - 1] = -std::numeric_limits<float>::infinity();
    REQUIRE(!pack_matrix_f32_host(with_ninf.data(), N, K, w4, s4));
    REQUIRE(w4.empty() && s4.empty());
}

void test_graph_key_isolation() {
    ds41::runtime::DsparkFullGraphKey k0{}, k1{}, k2{}, k3{};
    k0.B = k1.B = k2.B = k3.B = 1;
    k0.K = k1.K = k2.K = k3.K = 5;
    k0.blk = k1.blk = k2.blk = k3.blk = 5;
    k0.use_mxfp4 = 0u;
    k1.use_mxfp4 = 1u;
    k2.use_mxfp4 = 2u;
    k3.use_mxfp4 = 3u;
    REQUIRE(!(k0 == k1));
    REQUIRE(!(k1 == k2));
    REQUIRE(!(k2 == k3));
    ds41::runtime::DsparkFullGraphKeyHash hasher{};
    REQUIRE(hasher(k0) != hasher(k1));
    REQUIRE(hasher(k1) != hasher(k2));
    REQUIRE(hasher(k2) != hasher(k3));
}

} // namespace

int main() {
    test_env_and_mode();
    test_shape_and_bytes();
    test_tiled_pack_dequant_exact();
    test_graph_key_isolation();
    std::puts("test_dspark_mxfp4_head_host: PASS");
    return 0;
}
