#include "ds41_pack.h"
#include "ds41_cpu_ref.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#define DS41_REQUIRE(cond)                                                                         \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: requirement failed: %s\n", __FILE__, __LINE__,     \
                         #cond);                                                                   \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace ds41::pack {
bool verify_pack_file_exact(const std::string& path, size_t* out_tensors_verified);
}

// Packs of other weights with the same index and number of tensors must not pass as one set.
static void test_replicated_weights_digest() {
    using namespace ds41::pack;
    const auto entry = [](const char* name, SectionKind section, uint8_t sha) {
        TensorEntry e{};
        std::strcpy(e.name, name);
        e.section = section;
        e.sha256[31] = sha;
        return e;
    };
    // attn_sink and the expert are split: each rank has another part.
    const auto pack = [&](uint8_t rank, uint8_t norm, uint8_t gate) {
        return std::vector<TensorEntry>{
            entry("norm.weight", SEC_EMBED_HEAD, norm),
            entry("head.weight", SEC_EMBED_HEAD, uint8_t(100 + rank)),
            entry("layers.3.ffn.gate.weight", SEC_MHC_NORMS, gate),
            entry("layers.3.attn_norm.weight", SEC_MHC_NORMS, 7),
            entry("layers.30.attn.attn_sink", SEC_MHC_NORMS, uint8_t(120 + rank)),
            entry("layers.3.ffn.experts.0.w1.weight", SEC_MOE_EXPERTS, uint8_t(140 + rank)),
        };
    };
    const auto digest = [](const std::vector<TensorEntry>& p) { return replicated_weights_digest(p.data(), p.size()); };
    const uint64_t rank0 = digest(pack(0, 1, 2));
    DS41_REQUIRE(digest(pack(3, 1, 2)) == rank0);
    DS41_REQUIRE(digest(pack(3, 9, 2)) != rank0); // another final norm
    DS41_REQUIRE(digest(pack(3, 1, 9)) != rank0); // another router
    auto swapped = pack(0, 1, 2);
    std::swap(swapped[0], swapped[3]);
    DS41_REQUIRE(digest(swapped) == rank0); // the order of the table is no part of it
    std::swap(swapped[0].sha256, swapped[3].sha256);
    DS41_REQUIRE(digest(swapped) != rank0); // but the names are
}

int main(int argc, char** argv) {
    test_replicated_weights_digest();
    const std::string path = (argc >= 2) ? argv[1] : "build/test_rank0.ds41";
    std::ifstream check(path);
    if (!check.good()) {
        std::printf("[INFO] %s not generated yet; run python3 -B pack/test_pack_roundtrip.py first\n", path.c_str());
        return 0;
    }
    size_t n = 0;
    bool ok = ds41::pack::verify_pack_file_exact(path, &n);
    DS41_REQUIRE(ok);
    if (argc < 2) DS41_REQUIRE(n == 4);
    else DS41_REQUIRE(n > 0);
    std::printf("[PASS] test_pack C++ verifier (%s): %zu tensors verified bit-exact SHA-256 (64 KiB O_DIRECT + hybrid 1b/2b/raw scales)\n",
                path.c_str(), n);
    return 0;
}
