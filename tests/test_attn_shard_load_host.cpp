// ============================================================================
// tests/test_attn_shard_load_host.cpp: DS41_SHARD_ATTN_DECODER: a rank of two places only its half of the decoder
// attention
//
// With the real pack loader and full-size attention tensors, on the host:
//   1. The placed block is, byte for byte, the block of the whole tensor that the runtime addresses for this rank.
//   2. Tensors of the encoder layers, scales and everything else are the same as without the switch.
//   3. The slab is smaller by exactly what cut_payload_bytes() says, which keeps the pack digest of the KV files.
//   4. A changed byte in the half that is not placed still fails the load.
//   5. One, three and four ranks never cut, and neither does an explicit DS41_DEC_CQSP64=1.
// ============================================================================

#include "ds41_attn_shard_load.hpp"
#include "ds41_tp_weight_check.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

namespace as = ds41::attn_shard_load;
namespace tp = ds41::tp;
using namespace ds41::pack;

int g_checks = 0;

#define CHECK(cond)                                                                            \
    do {                                                                                       \
        ++g_checks;                                                                            \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

uint64_t mix(uint64_t v) noexcept {
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
    return v ^ (v >> 31);
}

uint64_t elem_bytes(uint32_t dtype) noexcept { return dtype == DTYPE_F32 ? 4u : dtype == DTYPE_BF16 ? 2u : 1u; }

struct TempFile {
    std::string path;
    TempFile() {
        const char* dir = std::getenv("TMPDIR");
        path = std::string(dir && *dir ? dir : "/tmp") + "/ds41_attn_shard_XXXXXX";
        const int fd = ::mkstemp(path.data());
        CHECK(fd >= 0);
        ::close(fd);
    }
    ~TempFile() { (void)::unlink(path.c_str()); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

struct Spec { std::string name; uint32_t dtype; uint64_t rows, cols; }; // cols == 0: a vector

std::vector<Spec> attn(const std::string& layer) {
    const std::string p = layer + ".attn.";
    return {
        {p + "attn_sink", DTYPE_F32, 64u, 0u},
        {p + "wq_b.weight", DTYPE_F8_E4M3, 32768u, 1280u},
        {p + "wq_b.weight_scale", DTYPE_F8_E8M0, 1024u, 40u},
        {p + "wo_a.weight", DTYPE_F8_E4M3, 8192u, 4096u},
        {p + "wo_a.weight_scale", DTYPE_F8_E8M0, 256u, 128u},
        {p + "wo_b.weight", DTYPE_F8_E4M3, 5120u, 8192u},
        {p + "wo_b.weight_scale", DTYPE_F8_E8M0, 160u, 256u},
    };
}

// The layout of pack/ds41_pack.py: tensors at 256-byte boundaries, so they span the 16 MiB windows at odd places.
void write_pack(const std::string& path, uint32_t rank, uint32_t world, const std::vector<Spec>& specs) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f != nullptr);
    PackHeader h{};
    std::memcpy(h.magic, kPackMagic, sizeof(h.magic));
    h.version      = kPackVersion;
    h.rank         = rank;
    h.world_size   = world;
    h.num_tensors  = specs.size();
    h.table_offset = sizeof(PackHeader);
    h.data_offset  = kPackAlign;
    CHECK(std::fseek(f, static_cast<long>(h.data_offset), SEEK_SET) == 0);
    const std::vector<uint8_t> zeros(kPackAlign, 0u);
    std::vector<TensorEntry> es;
    uint64_t cur = h.data_offset;
    for (size_t t = 0; t < specs.size(); ++t) {
        const uint64_t at = (cur + 255u) / 256u * 256u;
        CHECK(std::fwrite(zeros.data(), 1, at - cur, f) == at - cur);
        const Spec& s = specs[t];
        TensorEntry e{};
        std::strncpy(e.name, s.name.c_str(), sizeof(e.name) - 1u);
        e.dtype    = s.dtype;
        e.section  = SEC_EMBED_HEAD;
        e.ndim     = s.cols ? 2u : 1u;
        e.shape[0] = s.rows;
        e.shape[1] = s.cols;
        e.data_offset = at;
        e.data_nbytes = e.logical_nbytes = s.rows * (s.cols ? s.cols : 1u) * elem_bytes(s.dtype);
        std::vector<uint8_t> data(e.data_nbytes);
        for (size_t i = 0; i < data.size(); i += 8u) {
            const uint64_t v = mix((uint64_t{t + 1u} << 40) ^ i);
            std::memcpy(data.data() + i, &v, std::min<size_t>(8u, data.size() - i));
        }
        CHECK(std::fwrite(data.data(), 1, data.size(), f) == data.size());
        ds41::tp2::expb_detail::Sha256 sha;
        sha.update(data.data(), data.size());
        sha.finish(e.sha256);
        es.push_back(e);
        cur = at + data.size();
    }
    h.total_file_bytes = (cur + kPackAlign - 1u) / kPackAlign * kPackAlign;
    CHECK(std::fwrite(zeros.data(), 1, h.total_file_bytes - cur, f) == h.total_file_bytes - cur);
    CHECK(std::fseek(f, 0, SEEK_SET) == 0);
    CHECK(std::fwrite(&h, sizeof(h), 1, f) == 1u);
    CHECK(std::fwrite(es.data(), sizeof(TensorEntry), es.size(), f) == es.size());
    CHECK(std::fclose(f) == 0);
}

void flip_byte(const std::string& path, uint64_t at) {
    std::FILE* f = std::fopen(path.c_str(), "r+b");
    CHECK(f != nullptr && std::fseek(f, static_cast<long>(at), SEEK_SET) == 0);
    const int c = std::fgetc(f);
    CHECK(c != EOF && std::fseek(f, static_cast<long>(at), SEEK_SET) == 0);
    CHECK(std::fputc(c ^ 1, f) != EOF && std::fclose(f) == 0);
}

PackLoadOptions cut_options() {
    PackLoadOptions o{};
    o.block_of = &as::block_of;
    return o;
}

const TensorEntry& entry(const PackVmmLoader& l, const std::string& name) {
    const auto* e = l.find(name);
    CHECK(e != nullptr && l.tensor_data(e) != nullptr);
    return *e;
}

// Row and column of the whole matrix where the runtime starts to read, from the offsets it uses for this shape.
void check_layer(const PackVmmLoader& whole, const PackVmmLoader& cut, const std::string& layer, int rank) {
    const tp::AttnShard s = tp::attn_shard(rank, 2);
    const auto same = [&](const char* leaf, uint64_t row, uint64_t rows, uint64_t col, uint64_t cols) {
        const auto& a = entry(whole, layer + ".attn." + leaf);
        const auto& b = entry(cut, layer + ".attn." + leaf);
        const uint64_t el = elem_bytes(a.dtype), a_cols = a.ndim == 2u ? a.shape[1] : 1u;
        CHECK(b.shape[0] == rows && (b.ndim == 1u ? cols == 1u : b.shape[1] == cols));
        CHECK(b.data_nbytes == rows * cols * el && b.logical_nbytes == b.data_nbytes);
        CHECK(b.data_offset == a.data_offset && std::memcmp(a.sha256, b.sha256, 32) == 0);
        const auto* block = cut.block_of(&b);
        CHECK(block && block->row == row && block->rows == rows && block->col == col && block->cols == cols);
        CHECK(reinterpret_cast<uintptr_t>(cut.tensor_data(&b)) % kPackAlign == 0u);
        const uint8_t* pa = whole.tensor_data(&a);
        const uint8_t* pb = cut.tensor_data(&b);
        bool ok = true;
        for (uint64_t r = 0; r < rows; ++r) {
            ok &= std::memcmp(pa + ((row + r) * a_cols + col) * el, pb + r * cols * el, cols * el) == 0;
        }
        CHECK(ok);
    };
    // A sharded layer is read from its first row; the whole one from the rank's own offset.
    CHECK(s.wq_b_off(true) == 0 && s.wo_a_off(true) == 0 && s.head_off(true) == 0 && s.wo_b_col_off(s.o_mid) == 0);
    same("wq_b.weight", static_cast<uint64_t>(s.wq_b_off(false)), 16384u, 0u, 1280u);
    same("wo_a.weight", static_cast<uint64_t>(s.wo_a_off(false)), 4096u, 0u, 4096u);
    same("wo_b.weight", 0u, 5120u, static_cast<uint64_t>(s.wo_b_col_off(8192)), 4096u);
    same("attn_sink", static_cast<uint64_t>(s.head_off(false)), 32u, 0u, 1u);
}

void test_load() {
    std::vector<Spec> specs = {{"norm.weight", DTYPE_BF16, 384u, 0u}};
    const auto add = [&specs](const std::vector<Spec>& more) { specs.insert(specs.end(), more.begin(), more.end()); };
    add({attn("layers.19")[1], attn("layers.19")[5]});
    add(attn("layers.20"));
    add({{"layers.20.attn.wkv_b.weight", DTYPE_F8_E4M3, 8192u, 1280u}});
    add(attn("mtp.2"));

    for (int rank = 0; rank < 2; ++rank) {
        const TempFile file;
        write_pack(file.path, static_cast<uint32_t>(rank), 2u, specs);
        PackVmmLoader whole, cut;
        CHECK(whole.load_file(file.path, PackLoadOptions{}) && cut.load_file(file.path, cut_options()));
        CHECK(whole.cut_payload_bytes() == 0u && whole.block_of(&entry(whole, "layers.20.attn.wq_b.weight")) == nullptr);
        check_layer(whole, cut, "layers.20", rank);
        check_layer(whole, cut, "mtp.2", rank);
        // Two layers of 56 MiB. A sink takes one 64 KiB page either way.
        CHECK(cut.cut_payload_bytes() == 2u * (56u << 20));

        size_t cuts = 0;
        for (const auto& a : whole.entries()) {
            const auto& b = entry(cut, a.name);
            if (cut.block_of(&b)) { ++cuts; continue; }
            CHECK(a.data_nbytes == b.data_nbytes && a.shape[0] == b.shape[0] && a.shape[1] == b.shape[1]);
            CHECK(std::memcmp(whole.tensor_data(&a), cut.tensor_data(&b), a.data_nbytes) == 0);
        }
        CHECK(cuts == 8u);

        // The digest of the KV files adds up the same with and without the switch, once a section is skipped anyway.
        PackLoadOptions skip{};
        skip.skip_section_mask = 1u << SEC_VISION_VIT;
        PackVmmLoader skipped;
        CHECK(skipped.load_file(file.path, skip));
        CHECK(skipped.payload_bytes() == cut.payload_bytes() + cut.cut_payload_bytes());

        // A changed byte in the half that is not placed.
        const auto& e = entry(whole, "layers.20.attn.wq_b.weight");
        flip_byte(file.path, e.data_offset + (rank == 0 ? 20000u : 100u) * uint64_t{1280u} + 7u);
        PackVmmLoader bad;
        CHECK(!bad.load_file(file.path, cut_options()));
    }
}

void test_sharded_pack_stays() {
    // A pack that holds this rank's heads only: the shapes do not match, so nothing is cut twice.
    const TempFile file;
    write_pack(file.path, 1u, 2u, {{"layers.30.attn.wq_b.weight", DTYPE_F8_E4M3, 16384u, 1280u},
                                   {"layers.30.attn.wo_a.weight", DTYPE_F8_E4M3, 4096u, 4096u},
                                   {"layers.30.attn.wo_b.weight", DTYPE_F8_E4M3, 5120u, 4096u},
                                   {"layers.30.attn.attn_sink", DTYPE_F32, 32u, 0u}});
    PackVmmLoader l;
    CHECK(l.load_file(file.path, cut_options()) && l.cut_payload_bytes() == 0u);
    CHECK(entry(l, "layers.30.attn.wq_b.weight").shape[0] == 16384u);
}

void test_names() {
    const auto cuts = [](const char* name, uint32_t dtype, uint64_t rows, uint64_t cols) {
        TensorEntry e{};
        std::strncpy(e.name, name, sizeof(e.name) - 1u);
        e.dtype = dtype;
        e.ndim = cols ? 2u : 1u;
        e.shape[0] = rows;
        e.shape[1] = cols;
        return as::block_of(e, 1, 2).set();
    };
    CHECK(cuts("layers.20.attn.wq_b.weight", DTYPE_F8_E4M3, 32768u, 1280u));
    CHECK(cuts("layers.39.attn.wo_b.weight", DTYPE_F8_E4M3, 5120u, 8192u));
    CHECK(cuts("mtp.0.attn.wo_a.weight", DTYPE_F8_E4M3, 8192u, 4096u));
    for (const char* other : {"layers.0.attn.wq_b.weight", "layers.19.attn.wq_b.weight", "layers.2.attn.wq_b.weight",
                              "layers.20.attn.wq_b.weight_scale", "layers.20.attn.idx_wq_b.weight", "layers..attn.wq_b.weight",
                              "layers.20.ffn.wq_b.weight", "vision.layers.20.attn.wq_b.weight", "mtp.attn.wq_b.weight", ""}) {
        CHECK(!cuts(other, DTYPE_F8_E4M3, 32768u, 1280u));
    }
    CHECK(!cuts("layers.20.attn.wq_b.weight", DTYPE_BF16, 32768u, 1280u));
}

// Any window size and any block give the bytes of a plain two-dimensional copy.
void test_parts() {
    const uint64_t rows = 13u, cols = 11u;
    for (const uint64_t el : {uint64_t{1u}, uint64_t{4u}}) {
        std::vector<uint8_t> src(rows * cols * el);
        for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(mix(i + el));
        for (uint64_t k = 0; k < 4000u; ++k) {
            TensorBlock b;
            b.row  = mix(k * 7u + 1u) % rows;
            b.rows = 1u + mix(k * 7u + 2u) % (rows - b.row);
            b.col  = mix(k * 7u + 3u) % cols;
            b.cols = 1u + mix(k * 7u + 4u) % (cols - b.col);
            const uint64_t win = 1u + mix(k * 7u + 5u) % src.size();
            std::vector<uint8_t> out(b.rows * b.cols * el, 0xEEu), tmp(win);
            uint64_t total = 0u;
            for (uint64_t at = 0u; at < src.size(); at += win) {
                const uint64_t n = std::min<uint64_t>(win, src.size() - at);
                const auto r = copy_block_part(b, cols, el, at, src.data() + at, n, tmp.data());
                CHECK(r.n <= n && r.off + r.n <= out.size() && (r.n == 0u || r.off == total));
                std::memcpy(out.data() + r.off, tmp.data(), r.n);
                total += r.n;
            }
            bool ok = total == out.size();
            for (uint64_t r = 0; ok && r < b.rows; ++r) {
                ok = std::memcmp(out.data() + r * b.cols * el, src.data() + ((b.row + r) * cols + b.col) * el, b.cols * el) == 0;
            }
            CHECK(ok);
        }
    }
}

void test_scales() {
    std::vector<uint8_t> all(160u * 256u);
    for (size_t i = 0; i < all.size(); ++i) all[i] = static_cast<uint8_t>(mix(i));
    auto s = all;
    CHECK(cut_block32_scales({0u, 5120u, 4096u, 4096u}, 160u, 256u, s) && s.size() == 160u * 128u);
    bool ok = true;
    for (size_t r = 0; r < 160u; ++r) ok &= std::memcmp(s.data() + r * 128u, all.data() + r * 256u + 128u, 128u) == 0;
    CHECK(ok);
    s = all;
    CHECK(!cut_block32_scales({16u, 32u, 0u, 8192u}, 160u, 256u, s));    // between two scales
    CHECK(!cut_block32_scales({0u, 5120u, 4096u, 8192u}, 160u, 256u, s)); // beyond the last column
    CHECK(!cut_block32_scales({0u, 5120u, 0u, 4096u}, 160u, 255u, s));    // not the scales of this weight
    CHECK(s == all);
}

void test_policy() {
    for (const int world : {1, 3, 4}) {
        for (const char* v : {static_cast<const char*>(nullptr), "", "0", "1"}) CHECK(!as::decide(world, v, false).on);
        CHECK(as::decide(world, "1", false).note && !as::decide(world, "0", false).note && !as::decide(world, nullptr, false).note);
    }
    CHECK(as::decide(2, "1", false).on && !as::decide(2, "0", false).on);
    CHECK(as::decide(2, nullptr, false).on == as::kDefaultOn && as::decide(2, "", false).on == as::kDefaultOn);
    CHECK(!as::decide(2, "1", true).on && as::decide(2, "1", true).note);
    CHECK(!as::decide(2, nullptr, true).on && !as::decide(2, nullptr, true).note);

    // What the cut leaves passes the runtime's own check of a layer.
    for (int rank = 0; rank < 2; ++rank) {
        const tp::AttnShard s = tp::attn_shard(rank, 2);
        tp::LayerShardDims d{};
        d.wq_b_rows = s.q_rows;
        d.wo_a_rows = s.o_mid;
        d.wo_b_cols = s.o_mid;
        d.sink_elems = s.heads;
        d.expert_inter = 1152;
        const tp::Fp8Dims w1{1152, 5120, 36, 160, true}, w2{5120, 1152, 160, 36, true};
        d.shared_w1 = w1; d.shared_w3 = w1; d.shared_w2 = w2;
        CHECK(tp::check_layer_shards(d, rank, 2) == nullptr);
    }
}

} // namespace

int main() {
    test_policy();
    test_names();
    test_parts();
    test_scales();
    test_sharded_pack_stays();
    test_load();
    std::printf("[PASS] attention shard load: %d checks\n", g_checks);
    return 0;
}
