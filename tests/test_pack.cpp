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
    const auto entry = [](const char* name, SectionKind section, uint64_t rows, uint64_t cols, int sha) {
        TensorEntry e{};
        std::strcpy(e.name, name);
        e.section = section;
        e.ndim = cols ? 2u : 1u;
        e.shape[0] = rows;
        e.shape[1] = cols;
        e.sha256[31] = static_cast<uint8_t>(sha);
        return e;
    };
    // With `split` (--shard-attn-decoder and --shard-wo-b), each rank has its own part of the projections and the sink.
    const auto pack = [&](int rank, bool split) {
        const uint64_t part = split ? 4u : 1u;
        const int own = split ? rank : 0;
        return std::vector<TensorEntry>{
            entry("norm.weight", SEC_EMBED_HEAD, 5120, 0, 1),
            entry("embed.weight", SEC_EMBED_HEAD, 129280, 5120, 2),
            entry("head.weight", SEC_EMBED_HEAD, 32320, 5120, 100 + rank),
            entry("layers.3.ffn.gate.weight", SEC_MHC_NORMS, 384, 5120, 3),
            entry("layers.0.attn.wq_a.weight", SEC_DENSE_ATTN, 1280, 5120, 4),
            entry("layers.30.attn.wq_b.weight", SEC_DENSE_ATTN, 32768 / part, 1280, 10 + own),
            entry("layers.30.attn.wq_b.scale", SEC_DENSE_ATTN, 1024 / part, 40, 20 + own),
            entry("layers.30.attn.wo_a.weight", SEC_DENSE_ATTN, 8192 / part, 4096, 30 + own),
            entry("layers.30.attn.wo_b.weight", SEC_DENSE_ATTN, 5120, 8192 / part, 40 + own),
            entry("layers.30.attn.wo_b.scale", SEC_DENSE_ATTN, 160, 256 / part, 50 + own),
            entry("layers.30.attn.attn_sink", SEC_MHC_NORMS, 64 / part, 0, 60 + own),
            entry("layers.3.ffn.experts.0.w1.weight", SEC_MOE_EXPERTS, 576, 2560, 140 + rank),
            entry("layers.3.ffn.shared_experts.w1.weight", SEC_SHARED_FFN, 576, 5120, 150 + rank),
            entry("vision.blocks.0.attn.wqkv.weight", SEC_VISION_VIT, 4608, 1536, 160 + rank),
            entry("image_start", SEC_VISION_VIT, 5120, 0, 5),
        };
    };
    const auto digest = [](const std::vector<TensorEntry>& p) { return replicated_weights_digest(p.data(), p.size()); };
    for (const bool split : {false, true}) {
        const uint64_t rank0 = digest(pack(0, split));
        DS41_REQUIRE(digest(pack(3, split)) == rank0);
        const auto p = pack(3, split);
        size_t counted = 0;
        for (size_t i = 0; i < p.size(); ++i) {
            auto other = p;
            other[i].sha256[0] ^= 1u; // one tensor of other weights
            counted += digest(other) != rank0;
        }
        DS41_REQUIRE(counted == (split ? 5u : 11u)); // all but the ones that differ between the ranks anyway, and vision
    }
    auto old = pack(1, false); // as packers before v0.7.0 wrote it
    old.back().section = SEC_DENSE_ATTN;
    DS41_REQUIRE(digest(old) == digest(pack(0, false)));
    auto swapped = pack(0, false);
    std::swap(swapped[0], swapped[3]);
    DS41_REQUIRE(digest(swapped) == digest(pack(0, false))); // the order of the table is no part of it
    std::swap(swapped[0].sha256, swapped[3].sha256);
    DS41_REQUIRE(digest(swapped) != digest(pack(0, false))); // but the names are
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
