#include "ds41_glp.hpp"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_sharded_embed.hpp"
#include "ds41_spec.hpp"
#include "ds41_startup_agree.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <unistd.h>

#define REQUIRE(cond)                                                                           \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);              \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

namespace {

static std::string tmp_path(const std::string& name) {
    return "/tmp/ds41_test_" + name + "_" + std::to_string(::getpid()) + ".gguf";
}

static std::vector<float> make_unit_dir(int H, uint32_t seed) {
    std::vector<float> v(static_cast<size_t>(H));
    uint32_t s = seed;
    double nsq = 0.0;
    for (int i = 0; i < H; ++i) {
        s = s * 1664525u + 1013904223u;
        float val = (static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
        v[i] = val;
        nsq += static_cast<double>(val) * static_cast<double>(val);
    }
    const double inv = 1.0 / std::sqrt(nsq);
    for (int i = 0; i < H; ++i) {
        v[i] = static_cast<float>(static_cast<double>(v[i]) * inv);
    }
    return v;
}

static void test_sharded_embed() {
    using Embed = ds41::ShardedEmbedTable;

    // 1. Exact DeepSeek-V4.1-Flash-1214 TP4 geometry & RAM savings
    static_assert(Embed::kVocabSize == 129280);
    static_assert(Embed::kHiddenSize == 5120);
    static_assert(Embed::kWorldSize == 4);
    static_assert(Embed::kRowsPerRank == 32320);
    static_assert(Embed::kFullBytesBf16 == 1323827200ULL);
    static_assert(Embed::kRankBytesBf16 == 330956800ULL);
    static_assert(Embed::kSavedBytesPerRank == 992870400ULL);

    // 2. Boundary mapping & fail-closed OOB checks
    REQUIRE(Embed::is_valid_token(0));
    REQUIRE(Embed::is_valid_token(129279));
    REQUIRE(!Embed::is_valid_token(-1));
    REQUIRE(!Embed::is_valid_token(129280));

    REQUIRE(Embed::owner_rank(0) == 0 && Embed::local_row(0) == 0);
    REQUIRE(Embed::owner_rank(32319) == 0 && Embed::local_row(32319) == 32319);
    REQUIRE(Embed::owner_rank(32320) == 1 && Embed::local_row(32320) == 0);
    REQUIRE(Embed::owner_rank(64639) == 1 && Embed::local_row(64639) == 32319);
    REQUIRE(Embed::owner_rank(64640) == 2 && Embed::local_row(64640) == 0);
    REQUIRE(Embed::owner_rank(96959) == 2 && Embed::local_row(96959) == 32319);
    REQUIRE(Embed::owner_rank(96960) == 3 && Embed::local_row(96960) == 0);
    REQUIRE(Embed::owner_rank(129279) == 3 && Embed::local_row(129279) == 32319);
    REQUIRE(Embed::owner_rank(-1) == -1 && Embed::local_row(-1) == -1);
    REQUIRE(Embed::owner_rank(129280) == -1 && Embed::local_row(129280) == -1);

    for (int r = 0; r < 4; ++r) {
        REQUIRE(Embed::global_token_id(r, 0) == r * 32320);
        REQUIRE(Embed::global_token_id(r, 32319) == r * 32320 + 32319);
    }
    REQUIRE(Embed::global_token_id(-1, 0) == -1);
    REQUIRE(Embed::global_token_id(4, 0) == -1);
    REQUIRE(Embed::global_token_id(0, 32320) == -1);

    // 3. Full 129,280-vocab TP4 4-rank gather parity (0-ULP bit-exact vs replicated table)
    constexpr int kTestVocab = Embed::kVocabSize; // full 129,280 vocab!
    constexpr int kTestH = 64;
    std::vector<uint16_t> full_table(static_cast<size_t>(kTestVocab) * kTestH);
    for (int tok = 0; tok < kTestVocab; ++tok) {
        for (int h = 0; h < kTestH; ++h) {
            uint16_t bits = static_cast<uint16_t>((tok * 131u + h * 17u) ^ 0xA55Au);
            // Inject tricky BF16 bit patterns (-0.0, subnormal, max finite)
            if (h == 0 && (tok % 4 == 0)) bits = 0x8000u; // -0.0 BF16
            if (h == 1 && (tok % 4 == 1)) bits = 0x0001u; // smallest subnormal
            if (h == 2 && (tok % 4 == 2)) bits = 0x7F7Fu; // max finite BF16
            full_table[static_cast<size_t>(tok) * kTestH + h] = bits;
        }
    }

    std::array<Embed, 4> shards;
    for (int r = 0; r < 4; ++r) {
        REQUIRE(shards[r].init_from_replicated(r, full_table.data(), kTestVocab, kTestH, 4));
        REQUIRE(shards[r].is_ready());
        REQUIRE(shards[r].rows_per_rank() == 32320);
    }
    std::array<const Embed*, 4> rank_ptrs = {&shards[0], &shards[1], &shards[2], &shards[3]};

    const std::vector<int32_t> query_tokens = {
        0, 1, 42, 32319, 32320, 32321, 50000, 64639,
        64640, 80000, 96959, 96960, 111111, 128799, 129264, 129279
    };
    std::vector<uint16_t> gathered(query_tokens.size() * kTestH, 0xFFFFu);
    REQUIRE(Embed::gather_tp4_bf16(rank_ptrs, query_tokens.data(), query_tokens.size(), gathered.data()));

    for (size_t i = 0; i < query_tokens.size(); ++i) {
        const uint16_t* ref = full_table.data() + static_cast<size_t>(query_tokens[i]) * kTestH;
        const uint16_t* got = gathered.data() + i * kTestH;
        REQUIRE(std::memcmp(ref, got, kTestH * sizeof(uint16_t)) == 0);
    }

    // 4. Production hidden dim (H = 5120) local slice lookup + copy/move safety + OOB fail-closed
    constexpr int kProdH = Embed::kHiddenSize;
    std::vector<uint16_t> small_vocab_full(static_cast<size_t>(4 * 8) * kProdH);
    for (size_t i = 0; i < small_vocab_full.size(); ++i) {
        small_vocab_full[i] = static_cast<uint16_t>((i * 257u + 13u) & 0xFFFFu);
    }
    Embed r2;
    REQUIRE(r2.init_from_replicated(2, small_vocab_full.data(), 32, kProdH, 4));
    Embed r2_moved(std::move(r2));
    REQUIRE(r2_moved.is_ready());
    std::vector<uint16_t> row_out(kProdH, 0xBEEFu);
    bool owned = false;
    // Token 17 -> rank 2, local row 1
    REQUIRE(r2_moved.lookup_local_bf16(17, row_out.data(), &owned));
    REQUIRE(owned);
    REQUIRE(std::memcmp(row_out.data(), small_vocab_full.data() + 17 * kProdH, kProdH * sizeof(uint16_t)) == 0);

    // Non-owner token 3 -> rank 0: returns true, owned=false, zeros row_out
    std::fill(row_out.begin(), row_out.end(), 0xBEEFu);
    REQUIRE(r2_moved.lookup_local_bf16(3, row_out.data(), &owned));
    REQUIRE(!owned);
    for (uint16_t v : row_out) REQUIRE(v == 0u);

    // OOB token -> fail-closed: returns false AND zeros output buffer!
    std::fill(row_out.begin(), row_out.end(), 0xBEEFu);
    REQUIRE(!r2_moved.lookup_local_bf16(-1, row_out.data(), &owned));
    REQUIRE(!owned);
    for (uint16_t v : row_out) REQUIRE(v == 0u);

    std::fill(row_out.begin(), row_out.end(), 0xBEEFu);
    REQUIRE(!r2_moved.lookup_local_bf16(32, row_out.data(), &owned));
    REQUIRE(!owned);
    for (uint16_t v : row_out) REQUIRE(v == 0u);

    // OOB in 4-rank gather -> fail-closed zero + false
    std::vector<int32_t> bad_batch = {0, 32320, 129280};
    std::vector<uint16_t> bad_out(bad_batch.size() * kTestH, 0xCAFEu);
    REQUIRE(!Embed::gather_tp4_bf16(rank_ptrs, bad_batch.data(), bad_batch.size(), bad_out.data()));
    for (uint16_t v : bad_out) REQUIRE(v == 0u);

    // 5. Audit P0-14 regressions: self-view aliasing, dst/shard overlap, and batch overflow
    {
        // 5a. init_view() MUST reject pointers aliasing owned_ storage BEFORE clearing owned_!
        const uint16_t* owned_row0 = r2_moved.local_row_ptr(16); // rank 2, local row 0
        const uint16_t* owned_row3 = r2_moved.local_row_ptr(19); // rank 2, local row 3
        REQUIRE(owned_row0 != nullptr && owned_row3 != nullptr);
        REQUIRE(!r2_moved.init_view(2, owned_row0, 32, kProdH, 4));
        REQUIRE(!r2_moved.init_view(2, owned_row3, 32, kProdH, 4));
        // Existing owned_ storage must remain completely intact after rejected self-view!
        REQUIRE(r2_moved.is_ready());
        std::vector<uint16_t> verify_row(kProdH, 0u);
        bool verify_owned = false;
        REQUIRE(r2_moved.lookup_local_bf16(17, verify_row.data(), &verify_owned) && verify_owned);
        REQUIRE(std::memcmp(verify_row.data(), small_vocab_full.data() + 17 * kProdH, kProdH * sizeof(uint16_t)) == 0);

        // 5b. lookup_local_bf16 & lookup_local_batch_bf16 MUST reject dst overlapping shard memory
        //     WITHOUT corrupting or zeroing shard memory!
        std::vector<uint16_t> view_backing(static_cast<size_t>(8) * 16u);
        for (size_t i = 0; i < view_backing.size(); ++i) {
            view_backing[i] = static_cast<uint16_t>(0x3000u + i);
        }
        const std::vector<uint16_t> view_snapshot = view_backing;
        Embed view_tbl;
        REQUIRE(view_tbl.init_view(0, view_backing.data(), 32, 16, 4));
        // Exact overlap on row 0
        REQUIRE(!view_tbl.lookup_local_bf16(0, view_backing.data()));
        // Partial overlap inside shard
        REQUIRE(!view_tbl.lookup_local_bf16(1, view_backing.data() + 5));
        // Even with OOB token_id, overlapping dst MUST NOT memset/corrupt shard!
        REQUIRE(!view_tbl.lookup_local_bf16(-1, view_backing.data()));
        REQUIRE(view_backing == view_snapshot);

        // Batch overlap (exact and tail overlap)
        const int32_t batch_toks[2] = {0, 1};
        REQUIRE(!view_tbl.lookup_local_batch_bf16(batch_toks, 2u, view_backing.data()));
        REQUIRE(!view_tbl.lookup_local_batch_bf16(batch_toks, 2u, view_backing.data() + 16));
        REQUIRE(view_backing == view_snapshot);

        // 5c. Batch overflow in n_tokens * hidden_size * sizeof(uint16_t) MUST be rejected!
        std::vector<uint16_t> small_dst(64u, 0xAAAAu);
        const size_t ovf_n = (std::numeric_limits<size_t>::max() / (16u * sizeof(uint16_t))) + 1u;
        REQUIRE(!view_tbl.lookup_local_batch_bf16(batch_toks, ovf_n, small_dst.data()));
        REQUIRE(!view_tbl.lookup_local_batch_bf16(batch_toks, std::numeric_limits<size_t>::max(), small_dst.data()));

        // 5d. gather_tp4_bf16 rejects overflow and overlapping output buffer!
        const size_t gather_ovf = (std::numeric_limits<size_t>::max() / (static_cast<size_t>(kTestH) * sizeof(uint16_t))) + 1u;
        REQUIRE(!Embed::gather_tp4_bf16(rank_ptrs, query_tokens.data(), gather_ovf, gathered.data()));
        std::array<std::vector<uint16_t>, 4> rank_view_backing;
        std::array<Embed, 4> view_shards;
        for (int r = 0; r < 4; ++r) {
            rank_view_backing[r].assign(8u * 16u, static_cast<uint16_t>(0x1111u + r));
            REQUIRE(view_shards[r].init_view(r, rank_view_backing[r].data(), 32, 16, 4));
        }
        std::array<const Embed*, 4> view_ptrs = {&view_shards[0], &view_shards[1], &view_shards[2], &view_shards[3]};
        REQUIRE(!Embed::gather_tp4_bf16(view_ptrs, batch_toks, 2u, rank_view_backing[2].data()));
    }

    std::printf("[PASS] ShardedEmbedTable: 129280x5120 TP4 sharding (+%.3f GB/rank freed), 0-ULP gather parity, fail-closed OOB & P0-14 alias/overflow guards!\n",
                static_cast<double>(Embed::kSavedBytesPerRank) / 1e9);
}

static void test_sha256_nist() {
    auto d0 = ds41::glp::sha256_bytes(nullptr, 0);
    REQUIRE(ds41::glp::sha256_to_hex(d0) ==
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    const char* abc = "abc";
    auto d1 = ds41::glp::sha256_bytes(reinterpret_cast<const uint8_t*>(abc), 3);
    REQUIRE(ds41::glp::sha256_to_hex(d1) ==
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    std::printf("[PASS] Self-contained FIPS 180-4 SHA-256 matches NIST test vectors!\n");
}

static void test_glp_roundtrip_and_namespace() {
    constexpr int H = ds41::glp::kExpectedHiddenSize;
    auto d0 = make_unit_dir(H, 101u);
    auto d14 = make_unit_dir(H, 202u);
    auto d39 = make_unit_dir(H, 303u);

    // Default stock state is disabled with namespace ID == 0 and empty hook_point_str (zero heap alloc)
    ds41::GlpFile stock;
    REQUIRE(!stock.enabled);
    REQUIRE(stock.is_noop());
    REQUIRE(stock.hook_point_str.empty());
    REQUIRE(stock.cache_namespace_id == ds41::glp::kStockCacheNamespaceId);
    REQUIRE(stock.cache_namespace_id == 0ULL);

    // Write GLP v2 and GLP v1 synthetic GGUF v3 files (unsorted layer order to verify canonical sort)
    const std::string path_v2 = tmp_path("valid_v2");
    ds41::SyntheticGlpSpec spec_v2;
    spec_v2.glp_version = 2;
    spec_v2.alpha = 0.75f;
    spec_v2.layer_dirs = {{39, d39}, {0, d0}, {14, d14}};
    std::string err;
    REQUIRE(ds41::write_synthetic_glp_gguf(path_v2, spec_v2, &err));

    ds41::GlpFile loaded_v2;
    REQUIRE(ds41::load_glp_gguf(path_v2, loaded_v2, &err));
    REQUIRE(loaded_v2.enabled);
    REQUIRE(!loaded_v2.is_noop());
    REQUIRE(loaded_v2.gguf_version == 3u);
    REQUIRE(loaded_v2.glp_version == 2u);
    REQUIRE(loaded_v2.mode == "project");
    REQUIRE(loaded_v2.hook_point_str == ds41::glp::kGlpHookPostLayer);
    REQUIRE(loaded_v2.file_alpha == 0.75f);
    REQUIRE(loaded_v2.effective_alpha == 0.75f);
    REQUIRE(loaded_v2.file_sha256_hex.size() == 64);
    REQUIRE(loaded_v2.effective_digest_hex.size() == 64);
    REQUIRE(loaded_v2.cache_namespace_id != 0ULL);
    REQUIRE(loaded_v2.layers.size() == 3);
    REQUIRE(loaded_v2.layers[0].layer_index == 0);
    REQUIRE(loaded_v2.layers[1].layer_index == 14);
    REQUIRE(loaded_v2.layers[2].layer_index == 39);
    REQUIRE(std::memcmp(loaded_v2.find_layer(0)->direction.data(), d0.data(), H * sizeof(float)) == 0);
    REQUIRE(std::memcmp(loaded_v2.find_layer(14)->direction.data(), d14.data(), H * sizeof(float)) == 0);
    REQUIRE(std::memcmp(loaded_v2.find_layer(39)->direction.data(), d39.data(), H * sizeof(float)) == 0);
    REQUIRE(loaded_v2.find_layer(1) == nullptr);

    // Also verify GLP v1 loads cleanly
    const std::string path_v1 = tmp_path("valid_v1");
    ds41::SyntheticGlpSpec spec_v1 = spec_v2;
    spec_v1.glp_version = 1;
    REQUIRE(ds41::write_synthetic_glp_gguf(path_v1, spec_v1, &err));
    ds41::GlpFile loaded_v1;
    REQUIRE(ds41::load_glp_gguf(path_v1, loaded_v1, &err));
    REQUIRE(loaded_v1.enabled && loaded_v1.glp_version == 1u);
    REQUIRE(loaded_v1.file_sha256_hex != loaded_v2.file_sha256_hex);
    REQUIRE(loaded_v1.cache_namespace_id != loaded_v2.cache_namespace_id);
    REQUIRE(loaded_v1.cache_namespace_id != 0ULL);

    // Namespace isolation across alpha overrides (including alpha=0 vs stock vs alpha=1.0)
    ds41::GlpFile loaded_a0, loaded_neg0, loaded_a1;
    REQUIRE(ds41::load_glp_gguf(path_v2, loaded_a0, &err, true, 0.0f));
    REQUIRE(ds41::load_glp_gguf(path_v2, loaded_neg0, &err, true, -0.0f));
    REQUIRE(ds41::load_glp_gguf(path_v2, loaded_a1, &err, true, 1.0f));

    REQUIRE(loaded_a0.is_noop());
    REQUIRE(loaded_a0.cache_namespace_id != 0ULL); // NEVER collides with stock (0)!
    REQUIRE(loaded_a0.cache_namespace_id == loaded_neg0.cache_namespace_id); // -0.0f == +0.0f
    REQUIRE(loaded_a0.cache_namespace_id != loaded_v2.cache_namespace_id);
    REQUIRE(loaded_a0.cache_namespace_id != loaded_a1.cache_namespace_id);
    REQUIRE(loaded_v2.cache_namespace_id != loaded_a1.cache_namespace_id);
    REQUIRE(loaded_a0.file_sha256_hex == loaded_a1.file_sha256_hex);
    REQUIRE(loaded_a0.effective_digest_hex != loaded_a1.effective_digest_hex);

    std::printf("[PASS] GLP GGUF v3 (v1/v2) round-trip + SHA-256 + (sha256, alpha) namespace isolation!\n");
}

static void test_glp_cpu_projection() {
    constexpr int H = ds41::glp::kExpectedHiddenSize;
    auto dir = make_unit_dir(H, 777u);

    constexpr int M_total = 6;
    constexpr int M_active = 3;
    std::vector<float> orig(static_cast<size_t>(M_total) * H);
    for (int m = 0; m < M_total; ++m) {
        for (int h = 0; h < H; ++h) {
            orig[static_cast<size_t>(m) * H + h] =
                std::sin(static_cast<float>(m * 31 + h) * 0.013f) * 3.5f;
        }
    }
    // Inject -0.0f and subnormal to verify bit-exact identity at alpha == 0
    orig[0] = -0.0f;
    orig[1] = std::numeric_limits<float>::denorm_min();

    // 1. alpha == 0.0f and -0.0f MUST be 0-ULP bit-exact no-op
    std::vector<float> buf0 = orig;
    ds41::apply_glp_rows_cpu(buf0.data(), dir.data(), M_total, H, 0.0f);
    REQUIRE(std::memcmp(buf0.data(), orig.data(), orig.size() * sizeof(float)) == 0);
    ds41::apply_glp_row_cpu(buf0.data(), dir.data(), H, -0.0f);
    REQUIRE(std::memcmp(buf0.data(), orig.data(), orig.size() * sizeof(float)) == 0);

    // 2. alpha == 1.0f on active_m = 3: removes full projection along dir, leaves padded rows untouched
    std::vector<float> buf1 = orig;
    ds41::apply_glp_rows_cpu(buf1.data(), dir.data(), M_active, H, 1.0f);
    for (int m = 0; m < M_active; ++m) {
        const float* row_in = orig.data() + static_cast<size_t>(m) * H;
        const float* row_out = buf1.data() + static_cast<size_t>(m) * H;
        double dot_in = 0.0;
        double dot_out = 0.0;
        double max_err = 0.0;
        for (int h = 0; h < H; ++h) {
            dot_in += static_cast<double>(row_in[h]) * static_cast<double>(dir[h]);
            dot_out += static_cast<double>(row_out[h]) * static_cast<double>(dir[h]);
        }
        REQUIRE(std::abs(dot_in) > 1e-2); // non-trivial projection actually occurred
        REQUIRE(std::abs(dot_out) < 1e-4); // orthogonal to dir after alpha=1.0 projection
        for (int h = 0; h < H; ++h) {
            double expected = static_cast<double>(row_in[h]) - dot_in * static_cast<double>(dir[h]);
            max_err = std::max(max_err, std::abs(static_cast<double>(row_out[h]) - expected));
        }
        REQUIRE(max_err < 1e-5);
    }
    // Padded rows [3..5] must be bit-identical
    REQUIRE(std::memcmp(buf1.data() + static_cast<size_t>(M_active) * H,
                        orig.data() + static_cast<size_t>(M_active) * H,
                        static_cast<size_t>(M_total - M_active) * H * sizeof(float)) == 0);

    // 3. alpha == 0.5f cuts projection along dir in half
    std::vector<float> buf_half = orig;
    ds41::apply_glp_row_cpu(buf_half.data(), dir.data(), H, 0.5f);
    double dot_orig = 0.0, dot_half = 0.0;
    for (int h = 0; h < H; ++h) {
        dot_orig += static_cast<double>(orig[h]) * static_cast<double>(dir[h]);
        dot_half += static_cast<double>(buf_half[h]) * static_cast<double>(dir[h]);
    }
    REQUIRE(std::abs(dot_half - 0.5 * dot_orig) < 1e-4);

    std::printf("[PASS] GLP CPU reference: alpha=0 bit-exact identity, alpha=1.0/0.5 accuracy, padded-row isolation!\n");
}

static void expect_reject(const std::string& path, const char* label) {
    ds41::GlpFile out;
    out.enabled = true;
    out.cache_namespace_id = 12345ULL;
    std::string err;
    const bool ok = ds41::load_glp_gguf(path, out, &err);
    REQUIRE(!ok);
    REQUIRE(!err.empty());
    REQUIRE(!out.enabled);
    REQUIRE(out.cache_namespace_id == 0ULL);
    std::printf("  [OK-REJECT] %-24s -> %s\n", label, err.c_str());
}

static void test_glp_invalid_files() {
    constexpr int H = ds41::glp::kExpectedHiddenSize;
    auto valid_dir = make_unit_dir(H, 999u);
    std::string err;

    // 1. Missing file
    expect_reject("/tmp/ds41_does_not_exist_ever.gguf", "missing_file");

    // 2. Bad magic
    {
        const std::string p = tmp_path("bad_magic");
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write("BADF\x03\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00", 24);
        ofs.close();
        expect_reject(p, "bad_magic");
    }

    // 3. Bad GGUF version (2)
    {
        const std::string p = tmp_path("bad_gguf_ver");
        ds41::SyntheticGlpSpec s;
        s.gguf_version = 2;
        s.layer_dirs = {{0, valid_dir}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        expect_reject(p, "bad_gguf_version");
    }

    // 4. Bad GLP version (4)
    {
        const std::string p = tmp_path("bad_glp_ver");
        ds41::SyntheticGlpSpec s;
        s.glp_version = 4;
        s.layer_dirs = {{0, valid_dir}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        expect_reject(p, "bad_glp_version");
    }

    // 5. Bad GLP mode
    {
        const std::string p = tmp_path("bad_mode");
        ds41::SyntheticGlpSpec s;
        s.mode = "add";
        s.layer_dirs = {{0, valid_dir}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        expect_reject(p, "bad_mode");
    }

    // 6. Layer index out of [0..39] (layer 40)
    {
        const std::string p = tmp_path("bad_layer_40");
        ds41::SyntheticGlpSpec s;
        s.layer_dirs = {{40, valid_dir}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        expect_reject(p, "layer_out_of_range");
    }

    // 7. Duplicate layer index
    {
        const std::string p = tmp_path("dup_layer");
        ds41::SyntheticGlpSpec s;
        s.layer_dirs = {{7, valid_dir}, {7, valid_dir}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        expect_reject(p, "duplicate_layer");
    }

    // 8. Wrong vector dimension (4096 != 5120)
    {
        const std::string p = tmp_path("bad_dim");
        ds41::SyntheticGlpSpec s;
        s.write_hidden_size_meta = false;
        s.layer_dirs = {{5, make_unit_dir(4096, 11u)}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        expect_reject(p, "wrong_vector_dim");
    }

    // 9. NaN in direction
    {
        const std::string p = tmp_path("nan_dir");
        auto nan_dir = valid_dir;
        nan_dir[123] = std::numeric_limits<float>::quiet_NaN();
        ds41::SyntheticGlpSpec s;
        s.layer_dirs = {{3, nan_dir}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        expect_reject(p, "nan_direction");
    }

    // 10. Unnormalized direction (norm == 2.0)
    {
        const std::string p = tmp_path("unnorm_dir");
        auto unnorm = valid_dir;
        for (float& v : unnorm) v *= 2.0f;
        ds41::SyntheticGlpSpec s;
        s.layer_dirs = {{3, unnorm}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        expect_reject(p, "unnormalized_direction");
    }

    // 11. Truncated payload
    {
        const std::string p = tmp_path("truncated");
        ds41::SyntheticGlpSpec s;
        s.layer_dirs = {{0, valid_dir}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        std::ifstream ifs(p, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        ifs.close();
        bytes.resize(bytes.size() - 16);
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        ofs.close();
        expect_reject(p, "truncated_payload");
    }

    // 12. GLP v3 missing hook_point
    {
        const std::string p = tmp_path("v3_missing_hook");
        ds41::SyntheticGlpSpec s;
        s.glp_version = 3;
        s.use_weightless_keys = true;
        s.hook_point = "";
        s.layer_dirs = {{10, valid_dir}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        expect_reject(p, "v3_missing_hook_point");
    }

    // 13. GLP v2 with hc_fold_pre_engram (requires v3)
    {
        const std::string p = tmp_path("v2_hc_fold");
        ds41::SyntheticGlpSpec s;
        s.glp_version = 2;
        s.use_weightless_keys = true;
        s.hook_point = ds41::glp::kGlpHookHcFoldPreEngram;
        s.layer_dirs = {{10, valid_dir}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        expect_reject(p, "v2_hc_fold_rejected");
    }

    // 14. Unknown hook_point
    {
        const std::string p = tmp_path("bad_hook");
        ds41::SyntheticGlpSpec s;
        s.glp_version = 2;
        s.use_weightless_keys = true;
        s.hook_point = "mlp_post_proj";
        s.layer_dirs = {{10, valid_dir}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        expect_reject(p, "unknown_hook_point");
    }

    // 15. Mismatched glp.content_sha256
    {
        const std::string p = tmp_path("bad_content_sha");
        ds41::SyntheticGlpSpec s;
        s.glp_version = 3;
        s.use_weightless_keys = true;
        s.hook_point = ds41::glp::kGlpHookHcFoldPreEngram;
        s.write_content_sha256 = true;
        s.content_sha256_override = std::string(64, 'a');
        s.layer_dirs = {{10, valid_dir}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        expect_reject(p, "content_sha256_mismatch");
    }

    // 16. Mismatched glp.layer_ids_zero_based
    {
        const std::string p = tmp_path("bad_layer_ids");
        ds41::SyntheticGlpSpec s;
        s.glp_version = 3;
        s.use_weightless_keys = true;
        s.hook_point = ds41::glp::kGlpHookHcFoldPreEngram;
        s.write_layer_ids = true;
        s.layer_ids_override = "10,11";
        s.layer_dirs = {{10, valid_dir}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        expect_reject(p, "layer_ids_mismatch");
    }

    // 17. Negative / excessive alpha in file or override + non-regular file (directory)
    {
        const std::string p = tmp_path("neg_alpha");
        ds41::SyntheticGlpSpec s;
        s.alpha = -0.25f;
        s.layer_dirs = {{0, valid_dir}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        expect_reject(p, "negative_file_alpha");
    }
    {
        const std::string p = tmp_path("big_alpha");
        ds41::SyntheticGlpSpec s;
        s.alpha = 9.0f;
        s.layer_dirs = {{0, valid_dir}};
        REQUIRE(ds41::write_synthetic_glp_gguf(p, s, &err));
        expect_reject(p, "excessive_file_alpha");
    }
    expect_reject("/tmp", "directory_non_regular");

    std::printf("[PASS] GLP fail-closed validation rejected all 19 invalid file cases!\n");
}

static void test_glp_weightless_v3_mhc_and_isolation() {
    constexpr int H = ds41::glp::kExpectedHiddenSize;
    auto d1 = make_unit_dir(H, 1001u);
    auto d14 = make_unit_dir(H, 1014u);
    auto d35 = make_unit_dir(H, 1035u);

    // 1. Official msuiche/weightless v3 hc_fold_pre_engram with content_sha256 + layer_ids_zero_based
    const std::string p_v3 = tmp_path("weightless_v3_hc_fold");
    ds41::SyntheticGlpSpec sv3;
    sv3.glp_version = 3;
    sv3.use_weightless_keys = true;
    sv3.hook_point = ds41::glp::kGlpHookHcFoldPreEngram;
    sv3.alpha = 0.65f;
    sv3.write_content_sha256 = true;
    sv3.write_layer_ids = true;
    sv3.layer_dirs = {{35, d35}, {1, d1}, {14, d14}};
    std::string err;
    REQUIRE(ds41::write_synthetic_glp_gguf(p_v3, sv3, &err));

    ds41::GlpFile gv3;
    REQUIRE(ds41::load_glp_gguf(p_v3, gv3, &err));
    REQUIRE(gv3.enabled && !gv3.is_noop());
    REQUIRE(gv3.glp_version == 3u);
    REQUIRE(gv3.hook_point == ds41::GlpHookPoint::HcFoldPreEngram);
    REQUIRE(gv3.hook_point_str == ds41::glp::kGlpHookHcFoldPreEngram);
    REQUIRE(gv3.content_sha256_hex.size() == 64u);
    REQUIRE(gv3.layers.size() == 3u);
    REQUIRE(gv3.layers[0].tensor_name == "direction.1");
    REQUIRE(gv3.layers[1].tensor_name == "direction.14");
    REQUIRE(gv3.layers[2].tensor_name == "direction.35");

    // 2. BF16 4-stream mHC residual_stream_post_layer linearity + 0-ULP alpha=0 identity
    constexpr int M_tok = 3;
    std::vector<uint16_t> h4_orig(static_cast<size_t>(M_tok) * 4u * H);
    for (int t = 0; t < M_tok; ++t) {
        for (int s = 0; s < 4; ++s) {
            for (int h = 0; h < H; ++h) {
                // Inject a realistic directional component (dot ~ 25..100 across H=5120,
                // well above BF16 per-element ULP quantization floor)
                const float v = std::sin(static_cast<float>(t * 97 + s * 31 + h) * 0.017f) * 2.5f +
                                25.0f * static_cast<float>(s + 1) * d14[h];
                h4_orig[(static_cast<size_t>(t) * 4u + s) * H + h] = ds41::f32_to_bf16_rn_cpu(v);
            }
        }
    }
    h4_orig[0] = 0x8000u; // -0.0 BF16
    h4_orig[1] = 0x0001u; // smallest BF16 subnormal

    // alpha == 0.0f -> 0-ULP bit-exact identity for BOTH BF16 hooks
    std::vector<uint16_t> h4_zero = h4_orig;
    ds41::apply_glp_rows_bf16_cpu(h4_zero.data(), d14.data(), M_tok * 4, H, 0.0f);
    REQUIRE(h4_zero == h4_orig);
    ds41::apply_glp_mhc4_mean_bf16_cpu(h4_zero.data(), d14.data(), M_tok, H, -0.0f);
    REQUIRE(h4_zero == h4_orig);

    // residual_stream_post_layer (alpha=1.0 on active_m=2*4=8 rows):
    // every stream s in 0..3 AND arbitrary pre_mix combination become orthogonal to d14!
    std::vector<uint16_t> h4_post = h4_orig;
    ds41::apply_glp_rows_bf16_cpu(h4_post.data(), d14.data(), 2 * 4, H, 1.0f);
    const float pre_mix[4] = {0.15f, 0.35f, 0.20f, 0.30f};
    for (int t = 0; t < 2; ++t) {
        double mix_dot_before = 0.0;
        double mix_dot_after = 0.0;
        for (int s = 0; s < 4; ++s) {
            double s_dot_before = 0.0;
            double s_dot_after = 0.0;
            for (int h = 0; h < H; ++h) {
                const float vb = ds41::bf16_to_f32_cpu(h4_orig[(static_cast<size_t>(t) * 4u + s) * H + h]);
                const float va = ds41::bf16_to_f32_cpu(h4_post[(static_cast<size_t>(t) * 4u + s) * H + h]);
                s_dot_before += static_cast<double>(vb) * static_cast<double>(d14[h]);
                s_dot_after  += static_cast<double>(va) * static_cast<double>(d14[h]);
            }
            REQUIRE(std::abs(s_dot_before) > 10.0);
            REQUIRE(std::abs(s_dot_after) < 0.25); // >99% directional ablation within BF16 precision
            mix_dot_before += static_cast<double>(pre_mix[s]) * s_dot_before;
            mix_dot_after  += static_cast<double>(pre_mix[s]) * s_dot_after;
        }
        REQUIRE(std::abs(mix_dot_before) > 20.0);
        REQUIRE(std::abs(mix_dot_after) < 0.25);
    }
    // Token 2 (rows 8..11) untouched bit-for-bit!
    REQUIRE(std::memcmp(h4_post.data() + 8u * H, h4_orig.data() + 8u * H, 4u * H * sizeof(uint16_t)) == 0);

    // hc_fold_pre_engram (alpha=1.0 on active_tokens=2):
    // 4-stream mean becomes orthogonal to d14, while inter-stream differences are preserved!
    std::vector<uint16_t> h4_fold = h4_orig;
    ds41::apply_glp_mhc4_mean_bf16_cpu(h4_fold.data(), d14.data(), 2, H, 1.0f);
    for (int t = 0; t < 2; ++t) {
        double mean_dot_before = 0.0;
        double mean_dot_after = 0.0;
        double max_diff_drift = 0.0;
        for (int h = 0; h < H; ++h) {
            const float mb = 0.25f * (
                ds41::bf16_to_f32_cpu(h4_orig[(t * 4 + 0) * H + h]) +
                ds41::bf16_to_f32_cpu(h4_orig[(t * 4 + 1) * H + h]) +
                ds41::bf16_to_f32_cpu(h4_orig[(t * 4 + 2) * H + h]) +
                ds41::bf16_to_f32_cpu(h4_orig[(t * 4 + 3) * H + h]));
            const float ma = 0.25f * (
                ds41::bf16_to_f32_cpu(h4_fold[(t * 4 + 0) * H + h]) +
                ds41::bf16_to_f32_cpu(h4_fold[(t * 4 + 1) * H + h]) +
                ds41::bf16_to_f32_cpu(h4_fold[(t * 4 + 2) * H + h]) +
                ds41::bf16_to_f32_cpu(h4_fold[(t * 4 + 3) * H + h]));
            mean_dot_before += static_cast<double>(mb) * static_cast<double>(d14[h]);
            mean_dot_after += static_cast<double>(ma) * static_cast<double>(d14[h]);
            const float d01_before = ds41::bf16_to_f32_cpu(h4_orig[(t * 4 + 1) * H + h]) -
                                     ds41::bf16_to_f32_cpu(h4_orig[(t * 4 + 0) * H + h]);
            const float d01_after  = ds41::bf16_to_f32_cpu(h4_fold[(t * 4 + 1) * H + h]) -
                                     ds41::bf16_to_f32_cpu(h4_fold[(t * 4 + 0) * H + h]);
            max_diff_drift = std::max(max_diff_drift, std::abs(static_cast<double>(d01_after - d01_before)));
        }
        REQUIRE(std::abs(mean_dot_before) > 30.0);
        REQUIRE(std::abs(mean_dot_after) < 0.25);
        REQUIRE(max_diff_drift < 0.1); // within BF16 rounding
    }
    REQUIRE(std::memcmp(h4_fold.data() + 8u * H, h4_orig.data() + 8u * H, 4u * H * sizeof(uint16_t)) == 0);

    // 3. ParkedSlotPrefixManager cache_namespace_id isolation
    ds41::ParkedSlotPrefixManager pmgr(4);
    std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60};
    pmgr.set_cache_namespace_id(ds41::glp::kStockCacheNamespaceId);
    REQUIRE(pmgr.park_slot(0, prompt, {{0, 6}}));
    REQUIRE(pmgr.find_longest_match(prompt.data(), prompt.size()).found);
    // Switch to GLP namespace -> stock parked prefix MUST NOT match!
    pmgr.set_cache_namespace_id(gv3.cache_namespace_id);
    REQUIRE(!pmgr.find_longest_match(prompt.data(), prompt.size()).found);
    // Park under GLP namespace -> matches GLP, NEVER matches stock or different alpha!
    REQUIRE(pmgr.park_slot(1, prompt, {{0, 6}}));
    auto m_glp = pmgr.find_longest_match(prompt.data(), prompt.size());
    REQUIRE(m_glp.found && m_glp.slot_id == 1);
    pmgr.set_cache_namespace_id(ds41::glp::kStockCacheNamespaceId);
    auto m_stock = pmgr.find_longest_match(prompt.data(), prompt.size());
    REQUIRE(m_stock.found && m_stock.slot_id == 0);

    // 4. StartupAgreement cross-rank GLP digest enforcement
    ds41::GlpFile gv3_a0;
    REQUIRE(ds41::load_glp_gguf(p_v3, gv3_a0, &err, true, 0.0f));
    std::array<ds41::StartupAgreement, 4> ranks{};
    for (int r = 0; r < 4; ++r) {
        ranks[r].abi_version = 2u;
        ranks[r].world_size = 4u;
        ranks[r].max_slots = 16u;
        ranks[r].kv_pool_tokens = 524288u;
        ranks[r].max_graph_m = 64u;
        ranks[r].flags = ds41::STARTUP_FLAG_GLP_ENABLED;
        ranks[r].glp_digest_u64 = gv3.cache_namespace_id;
    }
    REQUIRE(ds41::verify_cluster_agreement(ranks.data(), 4, &err));
    // Rank 3 with different alpha (0.0 vs 0.65) fails closed!
    ranks[3].glp_digest_u64 = gv3_a0.cache_namespace_id;
    REQUIRE(!ds41::verify_cluster_agreement(ranks.data(), 4, &err));
    REQUIRE(err.find("glp_digest_u64") != std::string::npos);

    std::printf("[PASS] GLP Weightless v3 (hc_fold_pre_engram) + 4-stream mHC BF16 + cache_namespace_id + StartupAgreement!\n");
}

// DS41_GLP_FUSED: the effective fusion switches are folded into the startup digest, so
// ranks that would pick different attention AllReduce ops (FP32 vs BF16-AG) fail closed.
static void set_glp_fused_env(const char* fused, const char* ffn, const char* ag) {
    auto apply = [](const char* name, const char* v) {
        if (v) setenv(name, v, 1); else unsetenv(name);
    };
    apply("DS41_GLP_FUSED", fused);
    apply("DS41_GLP_FUSED_FFN", ffn);
    apply("DS41_GLP_FUSED_AG", ag);
}

struct GlpFusedRankEnv {
    const char* fused;
    const char* ffn;
    const char* ag;
};

static bool glp_fused_cluster_agrees(const ds41::GlpFile& glp, const GlpFusedRankEnv (&env)[4],
                                     uint64_t base, std::string* err, uint64_t* rank0_digest = nullptr) {
    std::array<ds41::StartupAgreement, 4> ranks{};
    for (int r = 0; r < 4; ++r) {
        set_glp_fused_env(env[r].fused, env[r].ffn, env[r].ag);
        const ds41::GlpFusedSwitches sw =
            ds41::glp::effective_glp_fused_switches(glp, ds41::glp::glp_fused_switches_from_env());
        ranks[r].abi_version = 2u;
        ranks[r].world_size = 4u;
        ranks[r].max_slots = 16u;
        ranks[r].kv_pool_tokens = 524288u;
        ranks[r].max_graph_m = 64u;
        ranks[r].flags = ds41::STARTUP_FLAG_GLP_ENABLED;
        ranks[r].glp_digest_u64 = glp.cache_namespace_id;
        ranks[r].binary_digest_u64 = ds41::fold_glp_fused_startup_agreement(base, sw.ffn, sw.ag);
    }
    set_glp_fused_env(nullptr, nullptr, nullptr);
    if (rank0_digest) *rank0_digest = ranks[0].binary_digest_u64;
    return ds41::verify_cluster_agreement(ranks.data(), 4, err);
}

// Row model of a cached turn against a cold prefill, with the shipping planner.
//   - Default class (1,025 rows) and compiled class (4,096 rows): every kept or recomputed row outside an identical chunk comes from a
//     chunk of at least that many rows in both runs. With GLP such chunks may take different paths, which
//     is exact because both paths give the same bits (test_glp_pingpong_runtime_gpu).
//   - DS41_PREFIX_CLASS_MIN_M=7168: every row also takes the path of the cold prefill.
static void test_glp_pingpong_class_parity() {
    namespace pr = ds41::prefix_resume;
    constexpr int C = 16384;
    unsetenv("DS41_PREFILL_PINGPONG_MIN_M");
    REQUIRE(ds41::pingpong::effective_min_rows(false) == 7168);
    REQUIRE(ds41::pingpong::effective_min_rows(true) == 7168);
    setenv("DS41_PREFILL_PINGPONG_MIN_M", "4096", 1);
    REQUIRE(ds41::pingpong::effective_min_rows(false) == 4096 && ds41::pingpong::effective_min_rows(true) == 4096);
    unsetenv("DS41_PREFILL_PINGPONG_MIN_M");
    struct Case { bool glp; int kernel_min; };
    for (const Case& c : {Case{false, pr::kDefaultClassMinRows}, Case{true, pr::kDefaultClassMinRows}, Case{false, 4096}, Case{false, 7168}, Case{true, 4096}, Case{true, 7168}}) {
        const int lo = ds41::pingpong::effective_min_rows(c.glp);
        const bool same_path = c.kernel_min >= lo; // else a class chunk may be below the ping-pong bound
        pr::DispatchThresholds th; // as Ds41Tp4Runtime::prefix_resume_dispatch_thresholds builds it
        th.pp_min_m = std::min(lo, pr::kKernelClassMinRows);
        th = pr::with_class_min(th, c.kernel_min); // as prefix_dispatch_thresholds
        REQUIRE(pr::class_min_rows(C, th) == c.kernel_min);
        auto path = [&](int m) { // the runtime's choice for a chunk of m rows
            ds41::pingpong::PingPongConfig cfg;
            cfg.total_tokens = m;
            cfg.runtime_checks_scratch = true;
            const auto sel = ds41::pingpong::select_pingpong_mode(cfg);
            return m >= lo && sel.selected_mode != ds41::pingpong::PingPongMode::kSingleBatch && sel.split.valid;
        };
        for (int m = 64; m <= C; ++m) REQUIRE(path(m) == (m >= lo));
        auto cold_m = [&](int row, int P) { return std::min(C, P - row / C * C); };
        auto ok = [&](int m1, int m2) { return m1 == m2 || (std::min(m1, m2) >= c.kernel_min && (!same_path || path(m1) == path(m2))); };
        int plans = 0, short_tail = 0, crossed = 0;
        uint32_t x = 12345u;
        auto rnd = [&](int n) { x = x * 1103515245u + 12345u; return static_cast<int>((x >> 8) % static_cast<uint32_t>(n)); };
        for (int it = 0; it < 4000; ++it) {
            const int P0 = 6000 + rnd(90000), lcp = P0 - rnd(3000), P = std::max(lcp, P0) + 1 + rnd(it % 2 ? 600 : 20000);
            pr::Inputs in;
            in.donor_len = P0; in.lcp = lcp; in.prompt_len = P; in.chunk = C; in.disp = th;
            for (int p = 0; p < P0; p += C) in.prov.observe_prefill_chunk(p, std::min(C, P0 - p), P0, C, th);
            const pr::Plan pl = pr::plan_best(pr::kLevelCone, in);
            if (!pl.found) continue;
            ++plans;
            const int tail = P % C ? P % C : C;
            short_tail += tail < lo && tail > 1024;
            for (int row = 0; row < pl.keep_len; row += 64) REQUIRE(ok(cold_m(row, P0), cold_m(row, P))); // kept donor rows
            int m = pl.first_chunk;
            for (int at = pl.replay_start; at < P; at += m, m = std::min(C, P - at))
                for (int row = at; row < at + m; row += 64) REQUIRE(ok(m, cold_m(row, P))); // recomputed rows
            crossed += pl.first_chunk < lo;
        }
        REQUIRE(plans > 1000 && short_tail > 100 && (crossed > 0) == !same_path);
        std::printf("[PASS] cached turns, ping-pong from %d rows, class from %d: %d plans, %d with a short last chunk, %d starting in single-batch\n",
                    lo, c.kernel_min, plans, short_tail, crossed);
    }
}

// Ping-pong prefill with GLP: hc_fold vectors keep it, residual_stream_post_layer vectors do not,
// DS41_PP_GLP=0 restores the single-batch path, and alpha 0 (no steered layer) never blocks it.
static void test_glp_pingpong_policy() {
    using ds41::GlpHookPoint;
    using ds41::glp::glp_layer_blocks_pingpong;
    for (const bool sw : {false, true}) {
        for (const auto hook : {GlpHookPoint::HcFoldPreEngram, GlpHookPoint::PostLayerResidual}) {
            REQUIRE(!glp_layer_blocks_pingpong(false, hook, sw));
        }
        REQUIRE(glp_layer_blocks_pingpong(true, GlpHookPoint::PostLayerResidual, sw));
        REQUIRE(glp_layer_blocks_pingpong(true, GlpHookPoint::HcFoldPreEngram, sw) == !sw);
    }
    REQUIRE(ds41::glp::glp_fused_env_on("DS41_PP_GLP", ds41::glp::kGlpPingpongDefault)); // unset = on
    const uint64_t base = 0x9E3779B97F4A7C15ull;
    REQUIRE(ds41::fold_glp_pingpong_startup_agreement(base, false) == base); // stock, alpha 0, post-layer, switch off
    REQUIRE(ds41::fold_glp_pingpong_startup_agreement(base, true) != base);
    REQUIRE(ds41::fold_glp_pingpong_startup_agreement(base, true) != ds41::fold_glp_fused_startup_agreement(base, true, true));
    test_glp_pingpong_class_parity();
    std::printf("[PASS] GLP ping-pong policy + StartupAgreement\n");
}

static void test_glp_fused_startup_agreement() {
    constexpr int H = ds41::glp::kExpectedHiddenSize;
    ds41::GlpFile hc{};
    hc.enabled = true;
    hc.effective_alpha = 1.0f;
    hc.hook_point = ds41::GlpHookPoint::HcFoldPreEngram;
    hc.cache_namespace_id = 0x1234ull;
    ds41::GlpLayerDirection dir{};
    dir.layer_index = 5;
    dir.direction.assign(static_cast<size_t>(H), 0.0f);
    dir.direction[0] = 1.0f;
    hc.layers.push_back(dir);
    REQUIRE(hc.hc_fold_active());

    ds41::GlpFile post = hc;
    post.hook_point = ds41::GlpHookPoint::PostLayerResidual;
    ds41::GlpFile alpha0 = hc;
    alpha0.effective_alpha = 0.0f;
    REQUIRE(!post.hc_fold_active() && !alpha0.hc_fold_active());

    // Env parsing: master switch gates both parts, parts default on, "0" turns one off.
    set_glp_fused_env(nullptr, "1", "1");
    REQUIRE(ds41::glp::glp_fused_switches_from_env().ffn && ds41::glp::glp_fused_switches_from_env().ag); // default on
    set_glp_fused_env("0", nullptr, nullptr);
    REQUIRE(!ds41::glp::glp_fused_switches_from_env().ffn && !ds41::glp::glp_fused_switches_from_env().ag);
    set_glp_fused_env("1", nullptr, nullptr);
    REQUIRE(ds41::glp::glp_fused_switches_from_env().ffn && ds41::glp::glp_fused_switches_from_env().ag);
    set_glp_fused_env("1", "0", nullptr);
    REQUIRE(!ds41::glp::glp_fused_switches_from_env().ffn && ds41::glp::glp_fused_switches_from_env().ag);
    set_glp_fused_env("1", nullptr, "0");
    REQUIRE(ds41::glp::glp_fused_switches_from_env().ffn && !ds41::glp::glp_fused_switches_from_env().ag);
    set_glp_fused_env(nullptr, nullptr, nullptr);

    // Fold: both off leaves the digest unchanged; the three "on" combinations are distinct.
    const uint64_t base = 0x9E3779B97F4A7C15ull;
    const uint64_t d00 = ds41::fold_glp_fused_startup_agreement(base, false, false);
    const uint64_t d10 = ds41::fold_glp_fused_startup_agreement(base, true, false);
    const uint64_t d01 = ds41::fold_glp_fused_startup_agreement(base, false, true);
    const uint64_t d11 = ds41::fold_glp_fused_startup_agreement(base, true, true);
    REQUIRE(d00 == base);
    REQUIRE(d10 != base && d01 != base && d11 != base && d10 != d01 && d10 != d11 && d01 != d11);

    std::string err;
    uint64_t d0 = 0;
    const GlpFusedRankEnv all_off[4] = {{"0", nullptr, nullptr}, {"0", nullptr, nullptr},
                                        {"0", nullptr, nullptr}, {"0", nullptr, nullptr}};
    REQUIRE(glp_fused_cluster_agrees(hc, all_off, base, &err, &d0));
    REQUIRE(d0 == base); // flag off: identical digest to builds without DS41_GLP_FUSED
    const GlpFusedRankEnv all_on[4] = {{"1", nullptr, nullptr}, {"1", nullptr, nullptr},
                                       {"1", nullptr, nullptr}, {"1", nullptr, nullptr}};
    REQUIRE(glp_fused_cluster_agrees(hc, all_on, base, &err, &d0));
    REQUIRE(d0 == d11);
    const GlpFusedRankEnv all_default[4] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr},
                                            {nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};
    REQUIRE(glp_fused_cluster_agrees(hc, all_default, base, &err, &d0));
    REQUIRE(d0 == d11); // unset = on

    // Mixed ranks fail closed on binary_digest_u64.
    const GlpFusedRankEnv one_on[4] = {{"0", nullptr, nullptr}, {"0", nullptr, nullptr},
                                       {"1", nullptr, nullptr}, {"0", nullptr, nullptr}};
    err.clear();
    REQUIRE(!glp_fused_cluster_agrees(hc, one_on, base, &err));
    REQUIRE(err.find("binary_digest_u64") != std::string::npos);
    const GlpFusedRankEnv ag_mixed[4] = {{"1", nullptr, nullptr}, {"1", nullptr, "0"},
                                         {"1", nullptr, nullptr}, {"1", nullptr, nullptr}};
    err.clear();
    REQUIRE(!glp_fused_cluster_agrees(hc, ag_mixed, base, &err));
    REQUIRE(err.find("binary_digest_u64") != std::string::npos);
    const GlpFusedRankEnv ffn_mixed[4] = {{"1", "0", nullptr}, {"1", nullptr, nullptr},
                                          {"1", nullptr, nullptr}, {"1", nullptr, nullptr}};
    err.clear();
    REQUIRE(!glp_fused_cluster_agrees(hc, ffn_mixed, base, &err));

    // Part switches without the master switch have no effect -> still agree.
    const GlpFusedRankEnv parts_only[4] = {{"0", "0", nullptr}, {"0", nullptr, "1"},
                                           {"0", nullptr, nullptr}, {"0", "1", "1"}};
    REQUIRE(glp_fused_cluster_agrees(hc, parts_only, base, &err));

    // GLP not in hc_fold_pre_engram mode (post-layer hook, or alpha 0): switches are inert,
    // so mixed environments still agree and leave the digest unchanged.
    REQUIRE(glp_fused_cluster_agrees(post, one_on, base, &err, &d0) && d0 == base);
    REQUIRE(glp_fused_cluster_agrees(alpha0, one_on, base, &err, &d0) && d0 == base);

    std::printf("[PASS] DS41_GLP_FUSED effective switches in StartupAgreement: mixed ranks rejected, flag-off digest unchanged!\n");
}

// The runtime (env_glp_fused_*) and the startup agreement digest read one immutable
// snapshot; later environment changes (e.g. before an engine is re-created) change neither.
static void test_glp_fused_snapshot_is_immutable() {
    ds41::GlpFile hc{};
    hc.enabled = true;
    hc.effective_alpha = 1.0f;
    hc.hook_point = ds41::GlpHookPoint::HcFoldPreEngram;
    ds41::GlpLayerDirection dir{};
    dir.layer_index = 3;
    dir.direction.assign(static_cast<size_t>(ds41::glp::kExpectedHiddenSize), 0.0f);
    hc.layers.push_back(dir);

    // First use in this process: FUSED=1, AG=0.
    set_glp_fused_env("1", nullptr, "0");
    const ds41::GlpFusedSwitches& snap = ds41::glp::glp_fused_switches_snapshot();
    REQUIRE(snap.ffn && !snap.ag);
    const uint64_t base = 0x0123456789ABCDEFull;
    const ds41::GlpFusedSwitches eff0 = ds41::glp::effective_glp_fused_switches(hc, snap);
    const uint64_t digest0 = ds41::fold_glp_fused_startup_agreement(base, eff0.ffn, eff0.ag);

    // Environment changes afterwards: a fresh parse differs, the snapshot does not.
    set_glp_fused_env("1", "0", "1");
    REQUIRE(!ds41::glp::glp_fused_switches_from_env().ffn && ds41::glp::glp_fused_switches_from_env().ag);
    set_glp_fused_env(nullptr, nullptr, nullptr);
    const ds41::GlpFusedSwitches& again = ds41::glp::glp_fused_switches_snapshot();
    REQUIRE(&again == &snap);
    REQUIRE(again.ffn && !again.ag);
    const ds41::GlpFusedSwitches eff1 = ds41::glp::effective_glp_fused_switches(hc, again);
    REQUIRE(ds41::fold_glp_fused_startup_agreement(base, eff1.ffn, eff1.ag) == digest0);
    REQUIRE(digest0 == ds41::fold_glp_fused_startup_agreement(base, true, false));

    std::printf("[PASS] DS41_GLP_FUSED snapshot: runtime and startup digest share one immutable read of the environment!\n");
}

} // namespace

int main() {
    test_sharded_embed();
    test_sha256_nist();
    test_glp_roundtrip_and_namespace();
    test_glp_cpu_projection();
    test_glp_invalid_files();
    test_glp_weightless_v3_mhc_and_isolation();
    test_glp_fused_startup_agreement();
    test_glp_pingpong_policy();
    test_glp_fused_snapshot_is_immutable();
    std::printf("=== ALL HOST GLP & SHARDED EMBED TESTS PASSED ===\n");
    return 0;
}
