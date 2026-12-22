// The host half of the TP3 shard oracle (tests/tp3_shard_oracle.hpp) without a GPU: the hand-written slices,
// slicing and joining, number formats, the FP64 reference, the tolerance and the routing arrays.
//
//   build/test_tp3_shard_oracle_host                               self-checks
//   build/test_tp3_shard_oracle_host --join DIR WORLD OUT INTER    joins the packs of DIR and writes every
//                                                                  tensor of layer 0 to OUT/<name>, for
//                                                                  tests/test_tp3_oracle_packs_host.py
#include "tp3_shard_oracle.hpp"

#include "ds41_tp_layout.hpp"
#include "ds41_z2b_mxfp8.hpp"

#include <cstdlib>

using namespace ds41;
using namespace ds41::tp3_oracle;

#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #c); \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

static bool same(const tp::Range& r, int first, int n) { return r.begin() == first && r.size() == n; }

static void test_slices() {
    for (int world : {1, 3, 4}) for (int r = 0; r < world; ++r) {
        const Slice& s = slice_of(r, world);
        CHECK(same(tp::head_range(r, world), s.head0, s.heads) && same(tp::group_range(r, world), s.group0, s.groups));
        CHECK(same(tp::o_mid_range(r, world), s.mid0, s.mid) && same(tp::wq_b_rows(r, world), s.q0, s.q_rows));
        CHECK(same(tp::moe_inter_range(r, world), s.inter0, s.inter) && same(tp::vocab_range(r, world), s.vocab0, s.vocab));
    }
    std::printf("[PASS] slices of world_size 1, 3 and 4 match ds41_tp_layout.hpp\n");
}

static void test_formats() {
    CHECK(e4m3(0) == 0 && e4m3(1) == std::ldexp(1.0, -9) && e4m3(8) == std::ldexp(1.0, -6) && e4m3(0x38) == 1.0);
    CHECK(e4m3(0x7e) == 448 && e4m3(0xfe) == -448 && std::isnan(e4m3(0x7f)) && std::isnan(e4m3(0xff)));
    CHECK(e2m1(7) == 6 && e2m1(15) == -6 && e2m1(1) == 0.5 && ue8m0(127) == 1 && ue8m0(120) == 1.0 / 128);
    for (int b = 0; b < 256; ++b) if ((b & 127) != 127 && (b & 127) != 0) CHECK(to_e4m3(e4m3(uint8_t(b))) == b);
    for (int n = 0; n < 16; ++n) if (n & 7) CHECK(to_e2m1(e2m1(uint8_t(n))) == n);
    // 1-bit, 2-bit and raw rows of 10 columns.
    const Bytes hyb = {1, 100, 0x01, 0x02,  2, 50, 0xe4, 0x00, 0x03,  0, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
    CHECK((decode_scales(hyb, 3, 10) == Bytes{101, 100, 100, 100, 100, 100, 100, 100, 100, 101,
                                              50, 51, 52, 53, 50, 50, 50, 50, 53, 50,  9, 8, 7, 6, 5, 4, 3, 2, 1, 0}));
    for (int cols : {5120, 2304, 768, 576}) {
        const Mat a = random_mat(true, 64, cols, 0.02, 11);
        std::vector<uint32_t> offs;
        const Bytes b = encode_scales(a, offs);
        CHECK(decode_scales(b, 64, a.scale_cols()) == a.s && offs.size() == 64);
        bool mode[3] = {};
        for (uint32_t o : offs) mode[b[o]] = true;
        CHECK(mode[0] && mode[1] && mode[2]);
    }
    std::printf("[PASS] E4M3, E2M1, UE8M0 and hybrid scales\n");
}

static void test_join() {
    for (bool fp4 : {false, true}) {
        const Mat a = random_mat(fp4, 192, 2304, 0.02, 5);
        for (int world : {3, 4}) {
            std::vector<Mat> cols, rows;
            const int n = 2304 / world, m = 192 / world;
            for (int r = 0; r < world && m % 32 == 0; ++r) rows.push_back(rows_of(a, r * m, m));
            for (int r = 0; r < world; ++r) cols.push_back(cols_of(a, r * n, n));
            CHECK(join(cols, false) == a && (rows.empty() || join(rows, true) == a));
            std::swap(cols[0], cols[world - 1]);
            CHECK(!(join(cols, false) == a));
        }
        const auto v = decode(a);
        const int r = 131, c = 777;
        const double k = ue8m0(a.s[size_t(r / a.rows_per_scale()) * a.scale_cols() + c / 32]);
        const uint8_t b = a.w[size_t(r) * a.row_bytes() + (fp4 ? c / 2 : c)];
        CHECK(v[size_t(r) * a.cols + c] == float(k * (fp4 ? e2m1((b >> 4) & 15) : e4m3(b)))); // column 777 is odd
    }
    std::printf("[PASS] slices join to the same bytes, FP8 and FP4\n");
}

// What a rank computes: FP32, one rounding per 32 columns, like the block-scaled MMA of the kernels.
static std::vector<float> fp32_matmul(const std::vector<float>& a, int act_cols, int c0, const Mat& w, int m) {
    std::vector<float> y(size_t(m) * w.rows);
    parallel(w.rows, [&](int n) {
        std::vector<float> wr(w.cols);
        decode_row(w, n, wr.data());
        for (int i = 0; i < m; ++i) {
            float s = 0;
            for (int k = 0; k < w.cols; k += 32) s += float(dot(a.data() + size_t(i) * act_cols + c0 + k, wr.data() + k, 32));
            y[size_t(i) * w.rows + n] = s;
        }
    });
    return y;
}

static void test_tolerance() {
    constexpr int M = 8, N = 1024;
    struct Case { const char* name; int k; bool fp4; } cases[] = {{"wo_b", 8192, false}, {"W2", kMoeInterSize, true}};
    for (const Case& c : cases) {
        const Mat w = random_mat(c.fp4, N, c.k, 0.02, 9), act = random_mat(false, 32, c.k, 1.0, 10);
        const auto a = decode(act);
        std::vector<double> ref(size_t(M) * N, 0.0);
        std::vector<int> row(M);
        for (int m = 0; m < M; ++m) row[m] = m;
        add_matmul(ref, a.data(), row, w);

        const auto run = [&](int world, int wrong_c0) {
            std::vector<std::vector<float>> part;
            std::vector<double> sum(ref.size(), 0.0);
            for (int r = 0; r < world; ++r) {
                const Slice& s = slice_of(r, world);
                const int n = c.k == 8192 ? s.mid : s.inter, c0 = c.k == 8192 ? s.mid0 : s.inter0;
                const Mat wr = cols_of(w, r == world - 1 && wrong_c0 >= 0 ? wrong_c0 : c0, n);
                part.push_back(fp32_matmul(a, c.k, c0, wr, M));
            }
            return error(reduce(part), ref);
        };
        const Err e1 = error(fp32_matmul(a, c.k, 0, w, M), ref), e3 = run(3, -1), e4 = run(4, -1);
        const Err bad = run(3, c.k == 8192 ? 2 * 2048 : 768); // rank * local_size, or the slice of rank 1
        std::printf("  %-5s relative RMS error: 1 rank %.2e, 3 ranks %.2e, 4 ranks %.2e (ratio %.3f), wrong slice %.2e\n",
                    c.name, e1.rms, e3.rms, e4.rms, e3.rms / e4.rms, bad.rms);
        CHECK(acceptable(e3, e4) && e3.rms < e1.rms && e4.rms < e3.rms);
        CHECK(!acceptable(bad, e4) && bad.rms > 1e4 * e3.rms);
        // The FP64 reference of the shards adds up to that of the whole matrix.
        std::vector<double> sum(ref.size(), 0.0);
        for (int r = 0; r < 3; ++r) {
            const int n = c.k == 8192 ? kTp3[r].mid : kTp3[r].inter, c0 = c.k == 8192 ? kTp3[r].mid0 : kTp3[r].inter0;
            std::vector<float> ar(size_t(M) * n);
            for (int m = 0; m < M; ++m) std::copy_n(a.data() + size_t(m) * c.k + c0, n, ar.data() + size_t(m) * n);
            add_matmul(sum, ar.data(), row, cols_of(w, c0, n));
        }
        for (size_t i = 0; i < ref.size(); ++i) CHECK(std::fabs(sum[i] - ref[i]) < 1e-11);
    }
    Err nan_err;
    nan_err.finite = false;
    CHECK(!acceptable(nan_err, Err{1e-7, 1e-7, true}));
    std::printf("[PASS] three ranks are within %.2f of the error of four, a wrong slice is far outside\n", kRmsLimit);
}

static void test_reduce_order() {
    const std::vector<std::vector<float>> r = {{1e8f}, {-1e8f}, {1.0f}}, q = {{1.0f}, {1e8f}, {-1e8f}};
    CHECK(reduce(r)[0] == 1.0f && reduce(q)[0] == 0.0f); // (r0 + r1) + r2, not r0 + (r1 + r2)
    CHECK(reduce({{1e8f}, {1.0f}, {-1e8f}, {1.0f}})[0] == tp::canonical_sum(1e8f, 1.0f, -1e8f, 1.0f, 4));
    CHECK(reduce(q)[0] == tp::canonical_sum(1.0f, 1e8f, -1e8f, 0.0f, 3));
    std::printf("[PASS] reduction order\n");
}

static void test_route() {
    const Route big = route(192, 16, 3);
    for (int m : {1, 8, 32, 64, 128, 192}) {
        const Route r = route(m, 16, 3);
        CHECK(r.pairs() == m * kTopK && r.offs.back() == r.pairs() && r.offs.size() == r.active.size() + 1);
        std::vector<int> next(m, 0);
        for (size_t e = 0; e < r.active.size(); ++e) {
            CHECK(e == 0 || r.active[e] > r.active[e - 1]);
            for (int p = r.offs[e]; p < r.offs[e + 1]; ++p) {
                CHECK(p == r.offs[e] || r.rows[p] > r.rows[p - 1]);
                CHECK(r.slot[p] == next[r.rows[p]]++); // W2 waits for these tickets, a gap would hang it
            }
        }
        for (int n : next) CHECK(n == kTopK);
        // The experts of token 0 are the same in every pass.
        std::vector<int> a, b;
        for (size_t e = 0; e < r.active.size(); ++e) for (int p = r.offs[e]; p < r.offs[e + 1]; ++p) if (r.rows[p] == 0) a.push_back(r.active[e]);
        for (size_t e = 0; e < big.active.size(); ++e) for (int p = big.offs[e]; p < big.offs[e + 1]; ++p) if (big.rows[p] == 0) b.push_back(big.active[e]);
        CHECK(a == b);
    }
    std::printf("[PASS] routing arrays\n");
}

// The GPU test also runs wo_b and shared W2 from Z2B blobs. The synthetic weights must be compressible, or
// that part would be skipped.
static void test_z2b_compresses() {
    for (const Mat& a : {random_mat(false, kHiddenSize, 2048, 0.02, 21), random_mat(false, kHiddenSize, 768, 0.02, 22)}) {
        z2b::Z2bEncodeOptions o{};
        o.allow_delta4_scales = false;
        z2b::Z2bBlob blob;
        CHECK(z2b::encode_mxfp8(a.w.data(), a.s.data(), a.rows, a.cols, z2b::ScaleMode::Block32x32Raw8, o, blob) && blob.compressed);
    }
    std::printf("[PASS] synthetic FP8 weights compress to Z2B\n");
}

static void write(const std::string& path, const Bytes& b) {
    std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path.c_str(), "wb"), &std::fclose);
    CHECK(f && std::fwrite(b.data(), 1, b.size(), f.get()) == b.size());
}
static int join_packs(const std::string& dir, int world, const std::string& out, int inter) {
    try {
        const Layer x = PackSet(dir, world).layer(0, {0, 5}, inter);
        const auto put = [&](const std::string& n, const Mat& a) { write(out + "/" + n + ".weight", a.w); write(out + "/" + n + ".scale", a.s); };
        put("attn.wq_a", x.wq_a); put("attn.wkv", x.wkv); put("attn.wq_b", x.wq_b); put("attn.wo_a", x.wo_a); put("attn.wo_b", x.wo_b);
        put("ffn.shared_experts.w1", x.sh1); put("ffn.shared_experts.w3", x.sh3); put("ffn.shared_experts.w2", x.sh2);
        write(out + "/attn.q_norm.weight", x.q_norm); write(out + "/attn.kv_norm.weight", x.kv_norm); write(out + "/attn.attn_sink", x.sink);
        for (size_t e = 0; e < x.ids.size(); ++e) {
            const std::string n = "ffn.experts." + std::to_string(x.ids[e]) + ".";
            put(n + "w1", x.experts[e].w1); put(n + "w3", x.experts[e].w3); put(n + "w2", x.experts[e].w2);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 6 && std::string(argv[1]) == "--join") return join_packs(argv[2], std::atoi(argv[3]), argv[4], std::atoi(argv[5]));
    test_slices();
    test_formats();
    test_join();
    test_reduce_order();
    test_route();
    test_tolerance();
    test_z2b_compresses();
    return 0;
}
