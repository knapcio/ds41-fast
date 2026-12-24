// ============================================================================
// tests/test_waveD_embed_offload_host.cpp — DS41_OFFLOAD_EMBED: embed.weight on NVMe behind a host row cache
//
// Proves on the host, with the real pack loader and the real cache:
//   1. A full-size [129280, 5120] BF16 table: 10,000 random and 10,000 sequential ids, the first and the last row
//      and every bit pattern a BF16 can have come back bit for bit, against the same pack loaded resident.
//   2. The runtime's own staging code (src/runtime/22b_embed_stage.cuh) on a stand-in stream that runs as late as
//      CUDA allows gives every token the row that the resident table gives it, for chunks and for replayed graphs.
//   3. The weight slab is exactly 1,262.5 MiB smaller, 1,102.5 MiB after the 160 MiB of hot rows.
//   4. Truncated, changed or swapped rows, a bad SHA-256, a wrong shape and ids outside the vocabulary fail closed,
//      and the cache still serves correct rows afterwards.
//   5. Worlds 3 and 4 never offload, and a load without a sink places every tensor where it was.
// ============================================================================

#include "ds41_embed_nvme_cache.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

namespace eo = ds41::embed_offload;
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

// The table's content, computable per element. Row 7 holds denormals, infinities, NaNs and both zeros in turn.
uint16_t elem(uint64_t row, uint64_t col) noexcept {
    static constexpr uint16_t kEdge[8] = {0x0000u, 0x8000u, 0x0001u, 0x807Fu, 0x7F80u, 0xFF80u, 0x7FC1u, 0xFFFFu};
    if (row == 7u) return kEdge[col & 7u];
    return static_cast<uint16_t>(mix((row << 11) ^ (col >> 2)) >> (16u * (col & 3u)));
}

struct TempFile {
    std::string path;
    TempFile() {
        const char* dir = std::getenv("TMPDIR");
        std::string t = std::string(dir && *dir ? dir : "/tmp") + "/ds41_waveD_XXXXXX";
        const int fd = ::mkstemp(t.data());
        CHECK(fd >= 0);
        ::close(fd);
        path = t;
    }
    ~TempFile() { (void)::unlink(path.c_str()); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

struct PackSpec {
    uint32_t world = 1u;
    uint32_t vocab = 1000u;
    uint32_t cols  = 640u;
    uint32_t dtype = DTYPE_BF16;
    bool     vision  = false; // a SEC_VISION_VIT tensor, which W <= 2 skips on its own
    bool     lonely  = false; // embed.weight alone in the loader's second 16 MiB window, behind a Vision tensor
    bool     bad_sha = false;
};

constexpr uint64_t kNormBytes = 768u; // embed.weight then starts at a 256-byte boundary that is no page boundary

// norm.weight, embed.weight, head.weight and maybe one vision tensor, laid out like pack/ds41_pack.py does.
void write_pack(const std::string& path, const PackSpec& s) {
    struct T { const char* name; uint32_t section, dtype; uint64_t rows, cols, bytes; };
    const uint64_t el = s.dtype == DTYPE_F32 ? 4u : 2u;
    std::vector<T> ts = {
        {"norm.weight", SEC_EMBED_HEAD, DTYPE_BF16, kNormBytes / 2u, 0u, kNormBytes},
        {"embed.weight", SEC_EMBED_HEAD, s.dtype, s.vocab, s.cols, s.vocab * uint64_t{s.cols} * el},
        {"head.weight", SEC_EMBED_HEAD, DTYPE_BF16, 64u, s.cols, 64u * uint64_t{s.cols} * 2u},
    };
    if (s.vision) ts.push_back({"vision.aligner.w2.weight", SEC_VISION_VIT, DTYPE_BF16, 512u, 512u, 512u * 1024u});
    if (s.lonely) ts = {ts[0], {"vision.aligner.w2.weight", SEC_VISION_VIT, DTYPE_BF16, 8192u, 1024u, 16u << 20}, ts[1]};

    std::FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f != nullptr);
    PackHeader h{};
    std::memcpy(h.magic, kPackMagic, sizeof(h.magic));
    h.version      = kPackVersion;
    h.world_size   = s.world;
    h.num_tensors  = ts.size();
    h.table_offset = sizeof(PackHeader);
    h.data_offset  = kPackAlign;
    CHECK(std::fseek(f, static_cast<long>(h.data_offset), SEEK_SET) == 0);
    uint64_t cur = h.data_offset;
    std::vector<TensorEntry> es;
    const std::vector<uint8_t> zeros(kPackAlign, 0u);
    std::vector<uint16_t> row;
    for (size_t t = 0; t < ts.size(); ++t) {
        const uint64_t at = (cur + 255u) / 256u * 256u;
        CHECK(std::fwrite(zeros.data(), 1, at - cur, f) == at - cur);
        TensorEntry e{};
        std::strncpy(e.name, ts[t].name, sizeof(e.name) - 1u);
        e.dtype = ts[t].dtype;
        e.section = ts[t].section;
        e.ndim = ts[t].cols ? 2u : 1u;
        e.shape[0] = ts[t].rows;
        e.shape[1] = ts[t].cols;
        e.data_offset = at;
        e.data_nbytes = e.logical_nbytes = ts[t].bytes;
        ds41::tp2::expb_detail::Sha256 sha;
        const uint64_t row_el = ts[t].bytes / ts[t].rows / 2u;
        row.resize(row_el);
        for (uint64_t r = 0; r < ts[t].rows; ++r) {
            const bool embed = std::strcmp(ts[t].name, eo::kTensorName) == 0;
            for (uint64_t c = 0; c < row_el; ++c) row[c] = elem(embed ? r : r + (t + 1u) * 1000003u, c);
            CHECK(std::fwrite(row.data(), 2, row_el, f) == row_el);
            sha.update(reinterpret_cast<const uint8_t*>(row.data()), row_el * 2u);
        }
        sha.finish(e.sha256);
        if (s.bad_sha && t == 1u) e.sha256[5] ^= 1u;
        es.push_back(e);
        cur = at + ts[t].bytes;
    }
    h.total_file_bytes = (cur + kPackAlign - 1u) / kPackAlign * kPackAlign;
    CHECK(std::fwrite(zeros.data(), 1, h.total_file_bytes - cur, f) == h.total_file_bytes - cur);
    CHECK(std::fseek(f, 0, SEEK_SET) == 0);
    CHECK(std::fwrite(&h, sizeof(h), 1, f) == 1u);
    CHECK(std::fwrite(es.data(), sizeof(TensorEntry), es.size(), f) == es.size());
    CHECK(std::fclose(f) == 0);
}

// Loader plus cache, wired the way create_engine() does it.
struct Offload {
    PackVmmLoader ldr;
    eo::EmbedNvmeCache cache;
    explicit Offload(eo::Geometry g = {}) : cache(g) {}
    bool load(const std::string& path) {
        PackLoadOptions o{};
        o.external_sink = &cache;
        return ldr.load_file(path, o);
    }
    const TensorEntry& entry() const { return *ldr.find(eo::kTensorName); }
    bool start(const std::string& path, std::string* err = nullptr) {
        return load(path) && cache.open(path, entry(), err);
    }
};

bool rows_match(const std::vector<int32_t>& ids, const std::vector<uint16_t>& got, uint32_t cols) {
    for (size_t m = 0; m < ids.size(); ++m) {
        for (uint32_t c = 0; c < cols; ++c) {
            if (got[m * cols + c] != elem(static_cast<uint64_t>(ids[m]), c)) return false;
        }
    }
    return true;
}

bool fetch_ok(eo::EmbedNvmeCache& c, const std::vector<int32_t>& ids) {
    std::vector<uint16_t> out(ids.size() * c.geometry().cols, 0xABCDu);
    std::string err;
    return c.fetch_rows_bf16(ids.data(), static_cast<int>(ids.size()), out.data(), &err) &&
           rows_match(ids, out, c.geometry().cols);
}

void patch_file(const std::string& path, uint64_t off, const void* bytes, size_t n) {
    const int fd = ::open(path.c_str(), O_WRONLY);
    CHECK(fd >= 0);
    CHECK(::pwrite(fd, bytes, n, static_cast<off_t>(off)) == static_cast<ssize_t>(n));
    CHECK(::fsync(fd) == 0);
    ::close(fd);
}

// ---- 0. a pack behind a symlink ----
void test_symlinked_pack() {
    for (uint32_t world : {1u, 2u, 3u, 4u}) {
        TempFile f;
        PackSpec s{};
        s.world = world;
        write_pack(f.path, s);
        const std::string link = f.path + ".link", dir_link = f.path + ".dir";
        CHECK(::symlink(f.path.c_str(), link.c_str()) == 0);
        CHECK(::symlink("/tmp", dir_link.c_str()) == 0);
        for (bool o_direct : {false, true}) {
            PackLoadOptions o{};
            o.use_o_direct = o_direct;
            PackVmmLoader direct, linked, dir;
            CHECK(direct.load_file(f.path, o) && linked.load_file(link, o));
            const auto* e = linked.find(eo::kTensorName);
            CHECK(e != nullptr && std::memcmp(linked.tensor_data(e), direct.tensor_data(direct.find(eo::kTensorName)), e->data_nbytes) == 0);
            CHECK(!dir.load_file(dir_link, o)); // still a regular file or nothing
        }
        CHECK(::unlink(link.c_str()) == 0 && ::unlink(dir_link.c_str()) == 0);
    }
}

// ---- 1. policy ----
void test_policy() {
    for (const char* env : {static_cast<const char*>(nullptr), "", "0", "1", "on", "off", "junk"}) {
        for (bool gpu_ids : {false, true}) {
            for (int w : {3, 4}) {
                const auto d = eo::decide(w, env, gpu_ids);
                CHECK(!d.offload && !d.fatal);
            }
        }
    }
    CHECK(eo::decide(1, nullptr, false).offload);
    CHECK(eo::decide(1, "1", false).offload && eo::decide(2, "1", false).offload);
    CHECK(!eo::decide(1, "0", false).offload && !eo::decide(1, "junk", false).offload);
    CHECK(!eo::decide(2, nullptr, false).offload && !eo::decide(2, "0", false).offload);
    // Token ids that only the GPU knows: the default steps aside, an explicit request is an error.
    CHECK(!eo::decide(1, nullptr, true).offload && !eo::decide(1, nullptr, true).fatal && eo::decide(1, nullptr, true).note);
    CHECK(!eo::decide(1, "1", true).offload && eo::decide(1, "1", true).fatal);
    CHECK(!eo::decide(1, "0", true).fatal);
}

// ---- 2. staged batches ----
void test_stage_plan() {
    std::vector<int32_t> uniq(eo::kStageRows), row_of(eo::kStageTokens);
    // As many distinct ids as fit: one batch ends exactly at kStageRows, the next id starts a new one.
    std::vector<int32_t> ids(1000);
    for (int i = 0; i < 1000; ++i) ids[static_cast<size_t>(i)] = i * 1024; // all collide in the low bits
    auto b = eo::plan_stage_batch(ids.data(), 1000, uniq.data(), row_of.data());
    CHECK(b.tokens == eo::kStageRows && b.rows == eo::kStageRows);
    // One id repeated: limited by tokens.
    ids.assign(9000, 42);
    b = eo::plan_stage_batch(ids.data(), 9000, uniq.data(), row_of.data());
    CHECK(b.tokens == eo::kStageTokens && b.rows == 1 && uniq[0] == 42);
    // A draft: anchor and noise token.
    const int32_t draft[5] = {17, 128799, 128799, 17, 128799};
    b = eo::plan_stage_batch(draft, 5, uniq.data(), row_of.data());
    CHECK(b.tokens == 5 && b.rows == 2 && row_of[0] == 0 && row_of[1] == 1 && row_of[2] == 1 && row_of[3] == 0);
    CHECK(eo::plan_stage_batch(draft, 0, uniq.data(), row_of.data()).tokens == 0);
}

// ---- 3. full size ----
void test_full_size() {
    TempFile f;
    PackSpec s{};
    s.vocab = static_cast<uint32_t>(ds41::kVocabSize);
    s.cols  = static_cast<uint32_t>(ds41::kHiddenSize);
    write_pack(f.path, s);

    Offload off;
    std::string err;
    CHECK(off.start(f.path, &err));
    const auto& e = off.entry();
    CHECK(off.ldr.tensor_data(&e) == nullptr && off.ldr.is_tensor_skipped(&e));
    CHECK(e.data_offset % 4096u != 0u);
    const auto& src = off.cache.source();
    CHECK(src.path == f.path && src.offset == e.data_offset && src.nbytes == 1323827200ULL);
    CHECK(std::memcmp(src.sha256.data(), e.sha256, 32u) == 0);

    // The same pack, resident, and offloaded once more. Their SHA-256 was checked a moment ago.
    ::setenv("DS41_SKIP_BOOT_SHA256", "1", 1);
    PackVmmLoader res;
    CHECK(res.load_file(f.path, true));
    {
        // Without the check, the windows inside the table must still be read for the row checksums.
        Offload quick;
        CHECK(quick.start(f.path, &err));
        std::vector<int32_t> spread;
        for (int32_t r = 0; r < 129280; r += 641) spread.push_back(r);
        CHECK(fetch_ok(quick.cache, spread));
    }
    ::unsetenv("DS41_SKIP_BOOT_SHA256");
    const auto* table = reinterpret_cast<const uint16_t*>(res.tensor_data(res.find(eo::kTensorName)));
    CHECK(table != nullptr);

    // Slab: the offloaded pack holds norm.weight and head.weight only, each padded to 64 KiB.
    const uint64_t rest = 65536u + (64u * 10240u + 65535u) / 65536u * 65536u;
    CHECK(off.ldr.payload_bytes() == rest);
    CHECK(off.ldr.external_payload_bytes() == 1323827200ULL);
    const uint64_t aligned_resident = off.ldr.payload_bytes() + off.ldr.external_payload_bytes();
    CHECK(aligned_resident - off.ldr.payload_bytes() - off.cache.geometry().hot_bytes() == 1156055040ULL);
    CHECK(res.payload_bytes() >= 1323827200ULL && res.payload_bytes() - off.ldr.payload_bytes() > 1323000000ULL);
    const uint64_t extra = off.cache.host_bytes() - off.cache.geometry().hot_bytes();
    CHECK(extra < (6ULL << 20)); // checksums, tables and read buffer
    for (const char* name : {"norm.weight", "head.weight"}) {
        const auto* a = off.ldr.find(name);
        const auto* b = res.find(name);
        CHECK(std::memcmp(off.ldr.tensor_data(a), res.tensor_data(b), a->data_nbytes) == 0);
    }

    const uint32_t H = s.cols;
    const auto same_as_resident = [&](const std::vector<int32_t>& ids) {
        std::vector<uint16_t> out(ids.size() * H);
        if (!off.cache.fetch_rows_bf16(ids.data(), static_cast<int>(ids.size()), out.data(), &err)) return false;
        for (size_t m = 0; m < ids.size(); ++m) {
            if (std::memcmp(out.data() + m * H, table + static_cast<size_t>(ids[m]) * H, H * 2u) != 0) return false;
        }
        return true;
    };
    CHECK(rows_match({0, 7, 16383, 16384, 129279}, [&] {
        std::vector<uint16_t> t;
        for (int r : {0, 7, 16383, 16384, 129279}) t.insert(t.end(), table + size_t(r) * H, table + size_t(r + 1) * H);
        return t;
    }(), H));

    // Pre-warmed: the first 16,384 ids need no read.
    std::vector<int32_t> ids;
    for (int32_t i = 0; i < 16384; i += 37) ids.push_back(i);
    CHECK(same_as_resident(ids));
    CHECK(off.cache.stats().nvme_rows == 0u);

    // 10,000 random ids over the whole vocabulary, in decode-sized and in larger calls.
    uint64_t seed = 20261224u;
    for (int done = 0; done < 10000;) {
        const int m = std::min(10000 - done, 1 + static_cast<int>(mix(++seed) % 700u));
        ids.resize(static_cast<size_t>(m));
        for (auto& id : ids) id = static_cast<int32_t>(mix(++seed) % 129280u);
        CHECK(same_as_resident(ids));
        done += m;
    }
    // 10,000 sequential ids up to the last row, then both ends again.
    for (int32_t first = 119280; first < 129280; first += 500) {
        ids.clear();
        for (int32_t i = first; i < first + 500; ++i) ids.push_back(i);
        CHECK(same_as_resident(ids));
    }
    CHECK(same_as_resident({129279, 0, 129279, 7, 16383, 16384, 0}));
    CHECK(off.cache.stats().nvme_rows > 10000u);

    // What the GPU does with a 16K prefill chunk: stage, then index the staged rows with the kernel's expression.
    std::vector<int32_t> chunk(16384);
    for (auto& id : chunk) {
        const uint64_t v = mix(++seed);
        id = static_cast<int32_t>((v & 7u) ? (v >> 8) % 3000u : (v >> 8) % 129280u); // mostly frequent ids
    }
    std::vector<int32_t> uniq(eo::kStageRows), row_of(eo::kStageTokens);
    std::vector<uint16_t> staged(static_cast<size_t>(eo::kStageRows) * H);
    int batches = 0;
    for (int at = 0; at < 16384; ++batches) {
        const auto b = eo::plan_stage_batch(chunk.data() + at, 16384 - at, uniq.data(), row_of.data());
        CHECK(b.tokens > 0 && b.rows > 0 && b.rows <= eo::kStageRows);
        CHECK(off.cache.fetch_rows_bf16(uniq.data(), b.rows, staged.data(), &err));
        bool same = true;
        for (int m = 0; m < b.tokens; ++m) {
            int tid = row_of[static_cast<size_t>(m)];
            if (tid < 0 || tid >= eo::kStageRows) tid = 0; // rt_embed_mhc_init_kernel
            same = same && std::memcmp(staged.data() + static_cast<size_t>(tid) * H,
                                       table + static_cast<size_t>(chunk[static_cast<size_t>(at + m)]) * H, H * 2u) == 0;
        }
        CHECK(same);
        at += b.tokens;
    }
    const auto st = off.cache.stats();
    std::printf("  full size: %llu rows fetched, %llu from NVMe in %llu batches; 16K chunk in %d staged batches\n",
                static_cast<unsigned long long>(st.rows), static_cast<unsigned long long>(st.nvme_rows),
                static_cast<unsigned long long>(st.batches), batches);
    std::printf("  slab %.1f MiB smaller, cache %.1f MiB, net %.1f MiB before the runtime's staging buffers\n",
                static_cast<double>(off.ldr.external_payload_bytes()) / 1048576.0,
                static_cast<double>(off.cache.host_bytes()) / 1048576.0,
                static_cast<double>(off.ldr.external_payload_bytes() - off.cache.host_bytes()) / 1048576.0);
}

// ---- 4. cache behaviour on a small table ----
constexpr eo::Geometry kSmall{1000u, 640u, 64u};

void test_small_cache() {
    TempFile f;
    write_pack(f.path, PackSpec{});
    Offload off(kSmall);
    CHECK(off.start(f.path));
    auto& c = off.cache;
    CHECK(c.is_hot(0) && c.is_hot(63) && !c.is_hot(64));

    // Repeats of a missing row cost one read.
    CHECK(fetch_ok(c, {500, 3, 500, 501, 500, 501}));
    CHECK(c.stats().nvme_rows == 2u && c.stats().rows == 6u && c.stats().batches == 1u);
    // The two least recently used rows made room: the highest pre-warmed ids, not the frequent low ones.
    CHECK(c.is_hot(500) && c.is_hot(501) && !c.is_hot(63) && !c.is_hot(62) && c.is_hot(61) && c.is_hot(0));
    // A row that was used survives the replacement of all others.
    for (int32_t r = 100; r < 163; ++r) CHECK(fetch_ok(c, {0, r}));
    CHECK(c.is_hot(0) && c.is_hot(162) && !c.is_hot(1) && !c.is_hot(500));
    CHECK(c.stats().nvme_rows == 2u + 63u); // row 0 never had to be read again

    // More distinct rows than the cache has slots, and more than one read batch, in one call; twice each.
    std::vector<int32_t> all;
    for (int32_t r = 0; r < 1000; ++r) all.push_back((r * 7) % 1000);
    all.insert(all.end(), all.begin(), all.begin() + 1000);
    CHECK(fetch_ok(c, all));
    CHECK(fetch_ok(c, all));
    CHECK(c.fetch_rows_bf16(nullptr, 0, nullptr));
}

void test_fail_closed() {
    std::vector<uint16_t> out(8u * kSmall.cols);
    std::string err;
    {
        // Ids outside the vocabulary: the whole call fails, nothing is substituted.
        TempFile f;
        write_pack(f.path, PackSpec{});
        Offload off(kSmall);
        CHECK(!off.cache.fetch_rows_bf16(std::vector<int32_t>{1}.data(), 1, out.data(), &err)); // not open yet
        CHECK(off.start(f.path));
        for (int32_t bad : {-1, 1000, INT_MIN, INT_MAX}) {
            const int32_t ids[3] = {5, bad, 700};
            err.clear();
            CHECK(!off.cache.fetch_rows_bf16(ids, 3, out.data(), &err));
            CHECK(err.find(std::to_string(bad)) != std::string::npos);
        }
        CHECK(!off.cache.fetch_rows_bf16(nullptr, 2, out.data(), &err));
        CHECK(!off.cache.is_hot(700) && fetch_ok(off.cache, {5, 700}));
    }
    {
        // One bit of a cold row flips on disk after boot, then the row is repaired.
        TempFile f;
        write_pack(f.path, PackSpec{});
        Offload off(kSmall);
        CHECK(off.start(f.path));
        const uint64_t at = off.entry().data_offset + 800u * 1280u;
        const uint16_t good = elem(800u, 0u), bad = good ^ 0x0010u;
        patch_file(f.path, at, &bad, 2u);
        err.clear();
        const int32_t ids[4] = {900, 800, 1, 900};
        CHECK(!off.cache.fetch_rows_bf16(ids, 4, out.data(), &err));
        CHECK(err.find("800") != std::string::npos);
        CHECK(!off.cache.is_hot(800) && !off.cache.is_hot(900));
        CHECK(fetch_ok(off.cache, {900, 1, 63})); // neighbours of the failed batch
        patch_file(f.path, at, &good, 2u);
        CHECK(fetch_ok(off.cache, {900, 800, 1, 900}));

        // Two intact rows in each other's place.
        std::vector<uint16_t> a(640u), b(640u);
        for (uint32_t c = 0; c < 640u; ++c) { a[c] = elem(300u, c); b[c] = elem(301u, c); }
        patch_file(f.path, off.entry().data_offset + 300u * 1280u, b.data(), 1280u);
        patch_file(f.path, off.entry().data_offset + 301u * 1280u, a.data(), 1280u);
        const int32_t swapped = 300;
        CHECK(!off.cache.fetch_rows_bf16(&swapped, 1, out.data(), &err));

        // The file loses its end.
        CHECK(::truncate(f.path.c_str(), static_cast<off_t>(off.entry().data_offset + 950u * 1280u)) == 0);
        const int32_t gone = 999;
        err.clear();
        CHECK(!off.cache.fetch_rows_bf16(&gone, 1, out.data(), &err) && !err.empty());
        CHECK(!off.cache.is_hot(999));
        CHECK(fetch_ok(off.cache, {2, 400, 800}));
    }
    {
        // Damage before boot: the loader refuses the pack and the cache never opens.
        TempFile f;
        PackSpec s{};
        s.bad_sha = true;
        write_pack(f.path, s);
        Offload off(kSmall);
        CHECK(!off.load(f.path) && !off.cache.ready());
        write_pack(f.path, PackSpec{});
        struct stat st{};
        CHECK(::stat(f.path.c_str(), &st) == 0 && ::truncate(f.path.c_str(), st.st_size - 65536) == 0);
        CHECK(!off.load(f.path) && !off.cache.ready());
        // The same objects work once the file is good, and the file must still be there for open().
        write_pack(f.path, PackSpec{});
        CHECK(off.load(f.path) && !off.cache.ready());
        CHECK(!off.cache.open(f.path + ".missing", off.entry(), &err) && !off.cache.ready());
        CHECK(::truncate(f.path.c_str(), 65536) == 0);
        CHECK(!off.cache.open(f.path, off.entry(), &err) && !off.cache.ready());
        write_pack(f.path, PackSpec{});
        CHECK(off.cache.open(f.path, off.entry(), &err) && fetch_ok(off.cache, {999, 0, 64}));
    }
    {
        // open() without a complete stream.
        TempFile f;
        write_pack(f.path, PackSpec{});
        PackVmmLoader plain;
        CHECK(plain.load_file(f.path, true));
        eo::EmbedNvmeCache c(kSmall);
        CHECK(!c.open(f.path, *plain.find(eo::kTensorName), &err) && !c.ready());
        const auto* e = plain.find(eo::kTensorName);
        const uint8_t* p = plain.tensor_data(e);
        CHECK(!c.absorb(*e, 1280u, p, 1280u));  // does not start at 0
        CHECK(c.absorb(*e, 0u, p, 1000u) && !c.absorb(*e, 1001u, p, 10u) && !c.absorb(*e, 0u, nullptr, 10u));
        // Pieces of any size give the same rows.
        size_t at = 0;
        for (uint64_t k = 1; at < e->data_nbytes; ++k) {
            const size_t n = std::min<size_t>(1u + mix(k) % 4000u, e->data_nbytes - at);
            CHECK(c.absorb(*e, at, p + at, n));
            at += n;
        }
        CHECK(!c.absorb(*e, at, p, 1u));
        CHECK(c.open(f.path, *e, &err) && fetch_ok(c, {0, 63, 64, 500, 999}));
    }
}

// ---- 5. loader ----
void test_loader() {
    TempFile f;
    // A table of another shape or type stays an ordinary resident tensor.
    for (int variant = 0; variant < 3; ++variant) {
        PackSpec s{};
        if (variant == 0) s.vocab = 999u;
        if (variant == 1) s.cols = 512u;
        if (variant == 2) s.dtype = DTYPE_F32;
        write_pack(f.path, s);
        Offload off(kSmall);
        CHECK(off.load(f.path));
        CHECK(off.ldr.external_payload_bytes() == 0u && off.ldr.tensor_data(&off.entry()) != nullptr);
        CHECK(!off.ldr.is_tensor_skipped(&off.entry()));
    }

    // Every world: without a sink all tensors keep their place in the file's own layout.
    for (uint32_t w = 1; w <= 4u; ++w) {
        PackSpec s{};
        s.world = w;
        write_pack(f.path, s);
        PackVmmLoader a, b;
        CHECK(a.load_file(f.path, true) && b.load_file(f.path, PackLoadOptions{}));
        for (const PackVmmLoader* l : {&a, &b}) {
            CHECK(l->payload_bytes() == l->header().total_file_bytes - l->header().data_offset);
            CHECK(l->skipped_payload_bytes() == 0u && l->external_payload_bytes() == 0u && l->skip_section_mask() == 0u);
            for (const auto& e : l->entries()) {
                CHECK(!l->is_tensor_skipped(&e));
                CHECK(l->tensor_data(&e) == l->slab_data() + (e.data_offset - l->header().data_offset));
            }
        }
        CHECK(std::memcmp(a.slab_data(), b.slab_data(), a.payload_bytes()) == 0);
    }

    // Together with the Vision section that W <= 2 leaves on NVMe.
    PackSpec v{};
    v.vision = true;
    write_pack(f.path, v);
    PackVmmLoader vis_only;
    CHECK(vis_only.load_file(f.path, true));
    CHECK(vis_only.skip_section_mask() == (1u << SEC_VISION_VIT));
    Offload off(kSmall);
    CHECK(off.start(f.path));
    CHECK(off.ldr.skip_section_mask() == vis_only.skip_section_mask());
    CHECK(off.ldr.is_tensor_skipped(off.ldr.find("vision.aligner.w2.weight")));
    CHECK(!off.ldr.is_tensor_skipped(off.ldr.find("head.weight")));
    CHECK(off.ldr.external_payload_bytes() == 1280000u && off.ldr.skipped_payload_bytes() == 1280000u + 524288u);
    CHECK(off.ldr.skipped_verified_tensors() == 2u);
    const auto sec = off.ldr.section_summary(SEC_EMBED_HEAD);
    CHECK(sec.total_tensors == 3u && sec.skipped_tensors == 1u && sec.skipped_bytes == 1280000u);
    // The engine's digest adds the external bytes: with the table resident the sum differs by its padding only.
    const uint64_t pad = (1280000u + 65535u) / 65536u * 65536u - 1280000u;
    CHECK(vis_only.payload_bytes() == off.ldr.payload_bytes() + off.ldr.external_payload_bytes() + pad);
    static_assert(eo::Geometry{}.table_bytes() % 65536u == 0u, "the real table has no padding, so the digests agree");
    std::vector<uint8_t> tmp;
    CHECK(!off.ldr.copy_tensor_to_host(&off.entry(), tmp));
    CHECK(fetch_ok(off.cache, {0, 999, 64}));

    // DS41_SKIP_BOOT_SHA256=1 must still fill the cache.
    ::setenv("DS41_SKIP_BOOT_SHA256", "1", 1);
    Offload quick(kSmall);
    CHECK(quick.start(f.path));
    CHECK(fetch_ok(quick.cache, {0, 999, 64}));
    PackSpec l{};
    l.lonely = true;
    write_pack(f.path, l);
    Offload lonely(kSmall);
    CHECK(lonely.start(f.path));
    ::unsetenv("DS41_SKIP_BOOT_SHA256");
    CHECK(fetch_ok(lonely.cache, {0, 999, 64}));
}

// ---- 6. src/runtime/22b_embed_stage.cuh on a stand-in stream ----
// Nothing on the stream runs before the host waits for it. A pinned buffer that is written again too early, or a
// staged row that is replaced before its kernel, therefore always shows.
namespace stage {

using ds41::kHiddenSize;
using ds41::kHcMult;
using __nv_bfloat16 = uint16_t;
struct dim3 { int x, y; dim3(int a, int b = 1) : x(a), y(b) {} };
enum cudaError_t { cudaSuccess = 0 };
enum { cudaHostAllocDefault, cudaEventDisableTiming, cudaMemcpyHostToDevice };

struct Stream {
    std::vector<std::function<void()>> work;
    size_t done = 0;
    void run_to(size_t n) { for (; done < n; ++done) work[done](); }
} g_stream;
using cudaStream_t = Stream*;
struct Event { size_t at = 0; };
using cudaEvent_t = Event*;
std::vector<std::unique_ptr<uint8_t[]>> g_mem;
std::vector<std::unique_ptr<Event>> g_events;

template <class T>
cudaError_t cudaMalloc(T** p, size_t n) {
    g_mem.emplace_back(new uint8_t[n]());
    *p = reinterpret_cast<T*>(g_mem.back().get());
    return cudaSuccess;
}
cudaError_t cudaHostAlloc(void** p, size_t n, int) { return cudaMalloc(p, n); }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, int) {
    g_events.emplace_back(new Event);
    *e = g_events.back().get();
    return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) { e->at = s->work.size(); return cudaSuccess; }
cudaError_t cudaEventSynchronize(cudaEvent_t e) { g_stream.run_to(e->at); return cudaSuccess; }
cudaError_t cudaMemcpyAsync(void* d, const void* h, size_t n, int, cudaStream_t s) {
    s->work.push_back([=] { std::memcpy(d, h, n); });
    return cudaSuccess;
}
bool check_cuda(cudaError_t e, const char*, std::string*) { return e == cudaSuccess; }

// rt_embed_mhc_init_kernel, src/runtime/05_embed_mhc.cuh.
struct {
    int launches = 0;
    auto launch(dim3 blocks, int threads, int, cudaStream_t s) {
        return [=, this_ = this](const int32_t* ids, const void* w, uint32_t dtype, __nv_bfloat16* h4, float* pre_mix,
                                 int M, int H, int rows, int32_t* topk_n, int32_t* cand_n) {
            CHECK(dtype == DTYPE_BF16 && blocks.y == M && blocks.x * threads >= H);
            ++this_->launches;
            s->work.push_back([=] {
                for (int m = 0; m < M; ++m) {
                    if (topk_n) topk_n[m] = 0;
                    if (cand_n) cand_n[m] = 0;
                    for (int k = 0; k < 4; ++k) pre_mix[m * 4 + k] = k == 0 ? 1.0f : 0.0f;
                    const int tid = ids[m] < 0 || ids[m] >= rows ? 0 : ids[m];
                    for (int k = 0; k < 4; ++k) {
                        std::memcpy(h4 + (size_t(m) * 4u + size_t(k)) * size_t(H),
                                    static_cast<const uint16_t*>(w) + size_t(tid) * size_t(H), size_t(H) * 2u);
                    }
                }
            });
        };
    }
} rt_embed_mhc_init_kernel;

struct Weights {
    struct View {
        const void* data; uint32_t dtype; int rows;
        bool valid() const { return data && rows > 0; }
    } view{};
    eo::EmbedNvmeCache* cache = nullptr;
    const View& embed_weight() const { return view; }
    eo::EmbedNvmeCache* embed_cache() const { return cache; }
};

// The members and signatures of include/ds41_tp4_runtime.hpp.
struct Ds41Tp4Runtime {
    struct EmbedSource { const int32_t* ids = nullptr; const void* data = nullptr; uint32_t dtype = 0u; int rows = 0; };
    struct EmbedStageSegment { uint16_t* h_rows = nullptr; int32_t* h_row_idx = nullptr; cudaEvent_t uploaded = nullptr; };
    struct { std::function<void()> abort_transport, poison_ring; } comm_;
    Weights* weights_ = nullptr;
    cudaStream_t stream_ = &g_stream;
    __nv_bfloat16* d_embed_staged_ = nullptr;
    int32_t* d_embed_row_idx_ = nullptr;
    EmbedStageSegment embed_stage_segs_[2];
    int embed_stage_next_ = 0;
    int embed_staged_tokens_ = 0;
    bool init_embed_stage(std::string* err_out);
    int  stage_embed_batch(const int32_t* token_ids, int M, std::string* err_out);
    bool stage_embed_rows(const int32_t* token_ids, int M, std::string* err_out);
    bool embed_source(const int32_t* d_token_ids, int M, EmbedSource& out, std::string* err_out) const;
    bool launch_embed_mhc_init(const int32_t* token_ids, const int32_t* d_token_ids, __nv_bfloat16* d_h4,
                               float* d_pre_mix, int M, int32_t* d_topk_n, int32_t* d_cand_n, std::string* err_out);
};

#define DS41_TP4_RUNTIME_TU 1
#include "embed_stage_host.inc"

struct Out {
    std::vector<uint16_t> h4;
    std::vector<float> pm;
    std::vector<int32_t> topk, cand;
    explicit Out(size_t M) : h4(M * 4u * size_t(kHiddenSize), 0xDEADu), pm(M * 4u, -1.0f), topk(M, -1), cand(M, -1) {}
    bool operator==(const Out& o) const { return h4 == o.h4 && pm == o.pm && topk == o.topk && cand == o.cand; }
};

void test() {
    TempFile f;
    PackSpec s{};
    s.vocab = 3000u;
    s.cols  = static_cast<uint32_t>(kHiddenSize);
    write_pack(f.path, s);
    PackVmmLoader res;
    CHECK(res.load_file(f.path, true));
    Offload off(eo::Geometry{s.vocab, s.cols, 512u});
    CHECK(off.start(f.path));

    Weights wr{{res.tensor_data(res.find(eo::kTensorName)), DTYPE_BF16, 3000}, nullptr};
    Weights wo{{nullptr, DTYPE_BF16, 3000}, &off.cache};
    Ds41Tp4Runtime r, o;
    int aborts = 0;
    r.weights_ = &wr;
    o.weights_ = &wo;
    o.comm_.abort_transport = [&] { ++aborts; };
    std::string err;
    CHECK(r.init_embed_stage(&err) && r.d_embed_staged_ == nullptr); // costs nothing with a resident table
    CHECK(o.init_embed_stage(&err) && o.d_embed_staged_ != nullptr);

    uint64_t seed = 7u;
    const auto random_ids = [&](size_t n, uint64_t range) {
        std::vector<int32_t> v(n);
        for (auto& id : v) id = static_cast<int32_t>(mix(++seed) % range);
        return v;
    };
    const auto drain = [&] { g_stream.run_to(g_stream.work.size()); };

    // Prefill: one kernel with a resident table, as many batches as it takes without. Same output everywhere.
    int n_launch = 0;
    for (const auto& [M, range] : std::vector<std::pair<size_t, uint64_t>>{{1, 3000}, {64, 3000}, {256, 3000}, {257, 3000},
                                                                           {2500, 3000}, {4200, 90}}) {
        const auto ids = random_ids(M, range);
        Out a(M), b(M), c(M);
        rt_embed_mhc_init_kernel.launches = 0;
        CHECK(r.launch_embed_mhc_init(ids.data(), ids.data(), a.h4.data(), a.pm.data(), int(M), a.topk.data(), a.cand.data(), &err));
        CHECK(rt_embed_mhc_init_kernel.launches == 1);
        rt_embed_mhc_init_kernel.launches = 0;
        CHECK(o.launch_embed_mhc_init(ids.data(), nullptr, b.h4.data(), b.pm.data(), int(M), b.topk.data(), b.cand.data(), &err));
        n_launch = std::max(n_launch, rt_embed_mhc_init_kernel.launches);
        // The second chunk of a pair follows while the first is still queued, without the counters.
        CHECK(o.launch_embed_mhc_init(ids.data(), nullptr, c.h4.data(), c.pm.data(), int(M), nullptr, nullptr, &err));
        drain();
        CHECK(a == b && a.h4 == c.h4 && a.pm == c.pm && c.topk[0] == -1);
    }
    CHECK(n_launch >= 9);

    // Decode: a graph keeps the addresses of its capture. Verify batch and draft take turns on the same buffers.
    const auto capture = [&](Ds41Tp4Runtime& rt, const int32_t* d_ids, int M, Out& dst) {
        Ds41Tp4Runtime::EmbedSource src{};
        CHECK(rt.embed_source(d_ids, M, src, &err));
        return [=, &dst] {
            rt_embed_mhc_init_kernel.launch(dim3((kHiddenSize + 255) / 256, M), 256, 0, &g_stream)(
                src.ids, src.data, src.dtype, dst.h4.data(), dst.pm.data(), M, kHiddenSize, src.rows, nullptr, nullptr);
        };
    };
    constexpr int kV = 64, kD = 9;
    std::function<void()> verify_graph, draft_graph;
    Out verify(kV), draft(kD);
    std::vector<std::pair<std::vector<int32_t>, std::vector<uint16_t>>> seen; // ids, stream 0 of the output
    seen.reserve(400);
    const auto keep = [&](const std::vector<int32_t>& ids, const Out& out) {
        seen.push_back({ids, std::vector<uint16_t>(out.h4.size())});
        auto* dst = seen.back().second.data();
        const auto* from = out.h4.data();
        const size_t n = out.h4.size() * 2u;
        g_stream.work.push_back([=] { std::memcpy(dst, from, n); });
    };
    for (int step = 0; step < 200; ++step) {
        const auto vi = random_ids(kV, 3000);
        CHECK(o.stage_embed_rows(vi.data(), kV, &err));
        if (!verify_graph) verify_graph = capture(o, nullptr, kV, verify);
        verify_graph();
        keep(vi, verify);
        const auto di = random_ids(kD, 3000);
        CHECK(o.stage_embed_rows(di.data(), kD, &err));
        if (!draft_graph) draft_graph = capture(o, nullptr, kD, draft);
        draft_graph();
        keep(di, draft);
    }
    drain();
    for (const auto& [ids, h4] : seen) {
        bool same = true;
        for (size_t m = 0; m < ids.size() * 4u; ++m) {
            same = same && std::memcmp(h4.data() + m * s.cols, static_cast<const uint16_t*>(wr.view.data) +
                                       size_t(ids[m / 4u]) * s.cols, s.cols * 2u) == 0;
        }
        CHECK(same);
    }

    // Failures: no kernel may run on rows of another batch, and the other rank is released at once.
    Ds41Tp4Runtime::EmbedSource src{};
    const auto many = random_ids(2000, 3000);
    CHECK(!o.embed_source(nullptr, kV, src, &err));                             // the draft's 9 rows are staged
    CHECK(!o.stage_embed_rows(many.data(), 2000, &err) && aborts == 0);         // more rows than one batch holds
    CHECK(!o.embed_source(nullptr, 2000, src, &err));
    std::vector<int32_t> bad = random_ids(300, 200);
    bad[290] = 3000;
    Out x(300);
    CHECK(!o.launch_embed_mhc_init(bad.data(), nullptr, x.h4.data(), x.pm.data(), 300, nullptr, nullptr, &err) && aborts == 1);
    CHECK(err.find("3000") != std::string::npos && !o.embed_source(nullptr, 300, src, &err));
    CHECK(!o.launch_embed_mhc_init(nullptr, nullptr, x.h4.data(), x.pm.data(), 300, nullptr, nullptr, &err) && aborts == 2);
    CHECK(o.stage_embed_rows(many.data(), 5, &err) && o.embed_source(nullptr, 5, src, &err));
    wr.view.data = nullptr;
    CHECK(!r.embed_source(nullptr, 5, src, &err) && err == "embed.weight not bound");
    drain();
}

} // namespace stage

// ---- 7. every reader of the table goes through the stage ----
void test_runtime_wiring() {
    const auto count = [](const char* file, const char* what) {
        std::ifstream in(std::string("src/runtime/") + file);
        CHECK(in.good());
        const std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        int n = 0;
        for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + 1u)) ++n;
        return n;
    };
    CHECK(count("22b_embed_stage.cuh", "embed_weight()") == 1);
    CHECK(count("29_decode_forward.cuh", "embed_weight()") == 0 && count("31_dspark_body.cuh", "embed_weight()") == 0);
    CHECK(count("29_decode_forward.cuh", "launch_embed_mhc_init(") == 4); // chunk, layer-major, both paired chunks
    CHECK(count("29_decode_forward.cuh", "stage_embed_rows(") == 1 && count("32_dspark_draft.cuh", "stage_embed_rows(") == 1);
    // 32_dspark_draft.cuh reads the table itself only for the causal refiner, which init() refuses to combine.
    CHECK(count("32_dspark_draft.cuh", "ew.data") == 4);
    CHECK(count("22_init_lifecycle.cuh", "weights_->embed_cache() && (causal_refiner_w_.valid || d_c1_)") == 1);
}

} // namespace

int main() {
    test_symlinked_pack();
    test_policy();
    test_stage_plan();
    test_small_cache();
    test_fail_closed();
    test_loader();
    stage::test();
    test_runtime_wiring();
    test_full_size();
    std::printf("PASS test_waveD_embed_offload_host (%d checks)\n", g_checks);
    return 0;
}
