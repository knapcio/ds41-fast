// tests/test_non_bos_guard_host.cpp - DS41_NON_BOS_GUARD: expert table, masked bias, switch and dispatch
// (host only). The router on a GB10 is tests/test_non_bos_guard_gpu.cu (`make test-non-bos-guard-gpu`).
#include "ds41_non_bos_guard.hpp"
#include "ds41_wide_csr.cuh"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace ds41;

#define CHECK(x) do { if (!(x)) { \
    std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

static bool listed(int layer, int expert) {
    for (const auto& e : non_bos::kExperts) if (e.layer == layer && e.expert == expert) return true;
    return false;
}

static void table() {
    static_assert(non_bos::kNumMasked == 22);
    std::set<std::pair<int, int>> pairs;
    std::set<int> layers;
    int sum = 0;
    for (const auto& e : non_bos::kExperts) {
        CHECK(e.layer >= 0 && e.layer < non_bos::kLayers && e.expert >= 0 && e.expert < non_bos::kRoutedExperts);
        CHECK(pairs.insert({e.layer, e.expert}).second);
        layers.insert(e.layer);
    }
    for (int L = 0; L < non_bos::kLayers; ++L) sum += non_bos::count_for_layer(L);
    CHECK(sum == 22 && layers.size() == 19u && *layers.begin() == 15 && *layers.rbegin() == 37);
    CHECK(non_bos::count_for_layer(29) == 2 && non_bos::count_for_layer(35) == 3);
    CHECK(non_bos::count_for_layer(36) == 0); // E370 is left out on purpose
    uint32_t digest = 0u; // of the table in sgl-project/sglang#58929: catches a wrong digit
    for (const auto& e : non_bos::kExperts) digest = digest * 1000003u + static_cast<uint32_t>(e.layer * 384 + e.expert);
    CHECK(digest == 0x5D07EF30u);
}

template <class T>
static void masked_bias(uint32_t dtype, T masked) {
    CHECK(non_bos::bias_bytes(dtype) == sizeof(T) * non_bos::kRoutedExperts);
    for (int L = 0; L < non_bos::kLayers; ++L) {
        std::vector<T> before(non_bos::kRoutedExperts), after;
        for (size_t i = 0; i < before.size(); ++i) before[i] = static_cast<T>(i + 1u);
        after = before;
        CHECK(non_bos::mask_bias(after.data(), dtype, L) == non_bos::count_for_layer(L));
        for (int e = 0; e < non_bos::kRoutedExperts; ++e) {
            CHECK(after[static_cast<size_t>(e)] == (listed(L, e) ? masked : before[static_cast<size_t>(e)]));
        }
    }
}

static void bias() {
    masked_bias<float>(pack::DTYPE_F32, -10000.0f);
    masked_bias<uint16_t>(pack::DTYPE_BF16, 0xC61Cu);
    const uint32_t bits = static_cast<uint32_t>(non_bos::kMaskedBiasBf16) << 16;
    float v = 0.0f;
    std::memcpy(&v, &bits, 4u);
    CHECK(v == -9984.0f);
    uint8_t untouched[4] = {1, 2, 3, 4};
    CHECK(non_bos::bias_bytes(0xFFFFu) == 0u && non_bos::mask_bias(untouched, 0xFFFFu, 15) == 0 && untouched[0] == 1);
    CHECK(non_bos::mask_bias(nullptr, pack::DTYPE_F32, 15) == 0);
}

static void policy() {
    CHECK(!non_bos::parse_env(nullptr) && !non_bos::parse_env("") && !non_bos::parse_env("0") && !non_bos::parse_env("on"));
    CHECK(non_bos::parse_env("1"));
    CHECK(non_bos::supported(4, 40, 384));
    for (int w = 1; w <= 3; ++w) CHECK(!non_bos::supported(w, 40, 384));
    CHECK(!non_bos::supported(4, 61, 384) && !non_bos::supported(4, 40, 256));
    CHECK(non_bos::startup_tag(0) == 0u && non_bos::startup_tag(22) != 0u && non_bos::startup_tag(22) != non_bos::startup_tag(21));
}

static std::string read(const char* path) {
    std::ifstream f(path);
    CHECK(f.good());
    return {std::istreambuf_iterator<char>(f), {}};
}

// A chunk with BOS must reach the only router that can keep the bias of the pack for one row.
static void dispatch() {
    const std::string moe = read("src/runtime/26_moe.cuh");
    size_t at = moe.find("const bool alt_bias_active = vl_bias_active || bos_bias_active;");
    CHECK(at != std::string::npos);
    CHECK(moe.find("!vl_bias_active", at) == std::string::npos);
    CHECK(moe.find("wide_csr::eligible(M, sp_active, alt_bias_active,", at) != std::string::npos);
    CHECK(!wide_csr::eligible(256, false, /*alternate bias*/ true, true) && wide_csr::eligible(256, false, false, true));
    const std::string fwd = read("src/runtime/29_decode_forward.cuh");
    CHECK(fwd.find("pp_cfg, vis_chunk_active_ || bos_chunk_active_, cfg_.start_layer") != std::string::npos);
    CHECK(fwd.find("|| vis_chunk_active_ || bos_chunk_active_;") != std::string::npos);
    CHECK(fwd.find("reject_if(weights_->non_bos_guard_active() && positions[0] == 0") != std::string::npos);
}

int main() {
    table();
    bias();
    policy();
    dispatch();
    std::puts("test_non_bos_guard_host OK");
    return 0;
}
